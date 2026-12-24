#!/usr/bin/env python3
"""Standalone zero-MMCV PyTorch -> TRT_BEV_OCC ONNX exporter for downloaded .pth checkpoints.

Directly constructs exact PyTorch modules matching Yzichen/FlashOCC / BEVDet checkpoints,
loads state_dict with strict=True (zero missing/unexpected keys), and exports ONNX using
our TensorRT custom plugins (bev_pool_v2 + optional TRT_FusedOccHead).

Currently supports:
  - flashocc_m0           : checkpoints/flashocc-r50-M0-256x704.pth (R50 + CustomFPN + LSS D=44 + OccHead 128->256->288)
  - bevdepth_pano         : checkpoints/panoptic-flashocc-r50-depth-tiny-pano/epoch_24_ema.pth
                            (R50 + CustomFPN + BEVDepth DepthNet(ASPP+SE) + OccHead 128->256->288 + Panoptic Centerness Head)
  - flashocc_m2_stereo    : checkpoints/flashocc-r50-4d-stereo-256x704.pth
                            (R50 + CustomFPN + BEVStereo4D SID D=88 + StereoCostVolume + AlignBEV/GatherBEV + OccHead 256->512->288)
  - flashocc_m3_swin_stereo: checkpoints/flashocc-stbase-4d-stereo-512x1408.pth
                            (Swin-Base + FPN_LSS + BEVStereo4D Linear D=88 + StereoCostVolume + AlignBEV/GatherBEV + OccHead 256->512->288)
  - bevdet_r50            : checkpoints/bevdet-r50-cbgs.pth
                            (R50 + CustomFPN + LSS D=59 128x128 BEV + CustomResNetBEV + FPN_LSS(640->256) + 1-task 10-class CenterHead)
  - bevdet_r50_4d         : checkpoints/bevdet-r50-4d-cbgs.pth
                            (R50 + CustomFPN + LSS D=59 C=80 128x128 BEV + pre_process(2 blocks) + AlignBEV + GatherBEV(curr_first=1) + CenterHead)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_occhead_onnx import fuse_occhead


# ---------------------------------------------------------------------------
# Custom TensorRT Plugin ONNX Symbolic Ops
# ---------------------------------------------------------------------------
class _BEVPoolV2Op(torch.autograd.Function):
    @staticmethod
    def forward(ctx, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                interval_starts, interval_lengths, out_h, out_w, out_z):
        c = feat.shape[-1]
        if out_z > 1:
            return feat.new_zeros((1, out_z, out_h, out_w, c))
        return feat.new_zeros((1, out_h, out_w, c))

    @staticmethod
    def symbolic(g, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                 interval_starts, interval_lengths, out_h, out_w, out_z):
        return g.op(
            "bev_pool_v2",
            depth, feat, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
            output_height_i=int(out_h),
            output_width_i=int(out_w),
            output_z_i=int(out_z),
        )


class _AlignBEVOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adj_feats, transforms):
        return adj_feats.clone()

    @staticmethod
    def symbolic(g, adj_feats, transforms):
        return g.op("AlignBEV", adj_feats, transforms)


class _GatherBEVOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adj_feats, curr_feat, flag, curr_first):
        b, adj_num, c, h, w = adj_feats.shape
        return curr_feat.new_zeros((b, (adj_num + 1) * c, h, w))

    @staticmethod
    def symbolic(g, adj_feats, curr_feat, flag, curr_first):
        return g.op("GatherBEV", adj_feats, curr_feat, flag, curr_first_i=int(curr_first))


class _StereoCostVolumeOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
                depth_start, depth_end, depth_step, depth_num, sid, bias, input_h, input_w):
        n, _, h, w = curr_stereo.shape
        return curr_stereo.new_zeros((n, int(depth_num), h, w))

    @staticmethod
    def symbolic(g, prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
                 depth_start, depth_end, depth_step, depth_num, sid, bias, input_h, input_w):
        return g.op(
            "StereoCostVolume",
            prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
            depth_start_f=float(depth_start),
            depth_end_f=float(depth_end),
            depth_step_f=float(depth_step),
            depth_num_i=int(depth_num),
            sid_i=int(sid),
            bias_f=float(bias),
            input_h_i=int(input_h),
            input_w_i=int(input_w),
        )


# ---------------------------------------------------------------------------
# Exact MMDet / BEVDet / FlashOCC Building Blocks (state_dict-compatible)
# ---------------------------------------------------------------------------
class ConvModuleWrapper(nn.Module):
    """Matches MMCV ConvModule state_dict naming: .conv and optional .bn."""
    def __init__(self, in_c, out_c, k, stride=1, padding=0, bias=True, with_bn=False, with_relu=False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=bias)
        self.with_bn = with_bn
        self.with_relu = with_relu
        if with_bn:
            self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        x = self.conv(x)
        if self.with_bn:
            x = self.bn(x)
        if self.with_relu:
            x = F.relu(x, inplace=True)
        return x


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class ResNet50Backbone(nn.Module):
    def __init__(self, out_indices=(2, 3)):
        super().__init__()
        self.out_indices = out_indices
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4),
            )
        layers = [Bottleneck(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * 4
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        outs = []
        for idx, layer in enumerate([self.layer1, self.layer2, self.layer3, self.layer4]):
            x = layer(x)
            if idx in self.out_indices:
                outs.append(x)
        return outs


class CustomFPN(nn.Module):
    def __init__(self, in_channels=(1024, 2048), out_channels=256, out_ids=(0,)):
        super().__init__()
        self.out_ids = out_ids
        self.lateral_convs = nn.ModuleList([
            ConvModuleWrapper(c, out_channels, 1, bias=True) for c in in_channels
        ])
        self.fpn_convs = nn.ModuleList([
            ConvModuleWrapper(out_channels, out_channels, 3, padding=1, bias=True)
            for i in range(len(in_channels)) if i in out_ids
        ])

    def forward(self, inputs):
        laterals = [lc(x) for lc, x in zip(self.lateral_convs, inputs)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="nearest"
            )
        return [self.fpn_convs[k](laterals[idx]) for k, idx in enumerate(self.out_ids)]


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class CustomResNetBEV(nn.Module):
    def __init__(self, numC_input=64, num_layer=(2, 2, 2), num_channels=(128, 256, 512), stride=(2, 2, 2)):
        super().__init__()
        layers = []
        curr_c = numC_input
        for i in range(len(num_layer)):
            ds = nn.Conv2d(curr_c, num_channels[i], 3, stride=stride[i], padding=1)
            blocks = [BasicBlock(curr_c, num_channels[i], stride=stride[i], downsample=ds)]
            curr_c = num_channels[i]
            for _ in range(num_layer[i] - 1):
                blocks.append(BasicBlock(curr_c, curr_c))
            layers.append(nn.Sequential(*blocks))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats


class FPN_LSS(nn.Module):
    def __init__(self, in_channels=640, out_channels=128, scale_factor=4,
                 input_feature_index=(0, 2), extra_upsample=2):
        super().__init__()
        self.input_feature_index = input_feature_index
        self.up = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=True)
        cf = 2 if extra_upsample is not None else 1
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * cf, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * cf),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels * cf, out_channels * cf, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * cf),
            nn.ReLU(inplace=True),
        )
        if extra_upsample is not None:
            self.up2 = nn.Sequential(
                nn.Upsample(scale_factor=extra_upsample, mode="bilinear", align_corners=True),
                nn.Conv2d(out_channels * cf, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 1, padding=0),
            )
        else:
            self.up2 = None

    def forward(self, feats):
        x2 = feats[self.input_feature_index[0]]
        x1 = self.up(feats[self.input_feature_index[1]])
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        if self.up2 is not None:
            x = self.up2(x)
        return x


class _ASPPModule(nn.Module):
    def __init__(self, inplanes, planes, kernel_size, padding, dilation):
        super().__init__()
        self.atrous_conv = nn.Conv2d(inplanes, planes, kernel_size, stride=1,
                                     padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.atrous_conv(x)))


class ASPP(nn.Module):
    def __init__(self, inplanes, mid_channels=96):
        super().__init__()
        self.aspp1 = _ASPPModule(inplanes, mid_channels, 1, padding=0, dilation=1)
        self.aspp2 = _ASPPModule(inplanes, mid_channels, 3, padding=6, dilation=6)
        self.aspp3 = _ASPPModule(inplanes, mid_channels, 3, padding=12, dilation=12)
        self.aspp4 = _ASPPModule(inplanes, mid_channels, 3, padding=18, dilation=18)
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, mid_channels, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
        )
        self.conv1 = nn.Conv2d(mid_channels * 5, inplanes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x1, x2, x3, x4 = self.aspp1(x), self.aspp2(x), self.aspp3(x), self.aspp4(x)
        x5 = F.interpolate(self.global_avg_pool(x), size=x4.shape[2:], mode="bilinear", align_corners=True)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)
        return self.relu(self.bn1(self.conv1(x)))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SELayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_reduce = nn.Conv2d(channels, channels, 1, bias=True)
        self.act1 = nn.ReLU()
        self.conv_expand = nn.Conv2d(channels, channels, 1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x, x_se):
        return x * self.gate(self.conv_expand(self.act1(self.conv_reduce(x_se))))


class BEVDepthNet(nn.Module):
    def __init__(self, in_channels=256, mid_channels=256, context_channels=64,
                 depth_channels=44, aspp_mid_channels=96):
        super().__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.context_conv = nn.Conv2d(mid_channels, context_channels, 1)
        self.bn = nn.BatchNorm1d(27)
        self.depth_mlp = Mlp(27, mid_channels, mid_channels)
        self.depth_se = SELayer(mid_channels)
        self.context_mlp = Mlp(27, mid_channels, mid_channels)
        self.context_se = SELayer(mid_channels)
        self.depth_conv = nn.Sequential(
            BasicBlock(mid_channels, mid_channels),
            BasicBlock(mid_channels, mid_channels),
            BasicBlock(mid_channels, mid_channels),
            ASPP(mid_channels, aspp_mid_channels),
            nn.Conv2d(mid_channels, depth_channels, 1),
        )

    def forward(self, x, mlp_input):
        mlp_input = self.bn(mlp_input.reshape(-1, mlp_input.shape[-1]))
        x = self.reduce_conv(x)
        context_se = self.context_mlp(mlp_input)[..., None, None]
        context = self.context_conv(self.context_se(x, context_se))
        depth_se = self.depth_mlp(mlp_input)[..., None, None]
        depth = self.depth_conv(self.depth_se(x, depth_se))
        return torch.cat([depth, context], dim=1)


class SimpleViewTransformer(nn.Module):
    def __init__(self, in_channels=256, out_channels=64, depth_num=44):
        super().__init__()
        self.D = depth_num
        self.out_channels = out_channels
        self.depth_net = nn.Conv2d(in_channels, depth_num + out_channels, 1)

    def forward(self, x, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, bev_h=200, bev_w=200):
        x = self.depth_net(x)
        depth = x[:, :self.D].softmax(dim=1)
        feat = x[:, self.D:self.D + self.out_channels].permute(0, 2, 3, 1).contiguous()
        bev = _BEVPoolV2Op.apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                                 interval_starts, interval_lengths, bev_h, bev_w, 1)
        return bev.permute(0, 3, 1, 2).contiguous()


class BEVDepthViewTransformer(nn.Module):
    def __init__(self, in_channels=256, out_channels=64, depth_num=44, aspp_mid_channels=96):
        super().__init__()
        self.D = depth_num
        self.out_channels = out_channels
        self.depth_net = BEVDepthNet(in_channels, in_channels, out_channels, depth_num, aspp_mid_channels)

    def forward(self, x, cam_params, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, bev_h=200, bev_w=200):
        x = self.depth_net(x, cam_params)
        depth = x[:, :self.D].softmax(dim=1)
        feat = x[:, self.D:self.D + self.out_channels].permute(0, 2, 3, 1).contiguous()
        bev = _BEVPoolV2Op.apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                                 interval_starts, interval_lengths, bev_h, bev_w, 1)
        return bev.permute(0, 3, 1, 2).contiguous()


class StereoDepthNet(nn.Module):
    """Exact BEVStereo DepthNet (view_transformer.py:515-672) with fused StereoCostVolume TRT plugin."""
    def __init__(self, in_channels=256, mid_channels=256, context_channels=80,
                 depth_channels=88, aspp_mid_channels=96,
                 depth_start=1.0, depth_end=45.0, depth_step=0.5,
                 sid=0, bias=5.0, input_h=256, input_w=704):
        super().__init__()
        self.depth_start = depth_start
        self.depth_end = depth_end
        self.depth_step = depth_step
        self.depth_channels = depth_channels
        self.sid = sid
        self.bias = bias
        self.input_h = input_h
        self.input_w = input_w

        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.context_conv = nn.Conv2d(mid_channels, context_channels, 1)
        self.bn = nn.BatchNorm1d(27)
        self.depth_mlp = Mlp(27, mid_channels, mid_channels)
        self.depth_se = SELayer(mid_channels)
        self.context_mlp = Mlp(27, mid_channels, mid_channels)
        self.context_se = SELayer(mid_channels)

        self.cost_volumn_net = nn.Sequential(
            nn.Conv2d(depth_channels, depth_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(depth_channels),
            nn.Conv2d(depth_channels, depth_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(depth_channels),
        )
        ds = nn.Conv2d(mid_channels + depth_channels, mid_channels, 1, 1, 0)
        self.depth_conv = nn.Sequential(
            BasicBlock(mid_channels + depth_channels, mid_channels, downsample=ds),
            BasicBlock(mid_channels, mid_channels),
            BasicBlock(mid_channels, mid_channels),
            ASPP(mid_channels, aspp_mid_channels),
            nn.Conv2d(mid_channels, depth_channels, 1),
        )

    def forward(self, x, mlp_input, prev_stereo, curr_stereo, curr2adjsensor, flag, cost_vol_override=None):
        mlp_flat = self.bn(mlp_input.reshape(-1, mlp_input.shape[-1]))
        x = self.reduce_conv(x)
        context_se = self.context_mlp(mlp_flat)[..., None, None]
        context = self.context_conv(self.context_se(x, context_se))
        depth_se = self.depth_mlp(mlp_flat)[..., None, None]
        depth = self.depth_se(x, depth_se)
        if cost_vol_override is not None:
            cv = cost_vol_override
        else:
            cv = _StereoCostVolumeOp.apply(
                prev_stereo, curr_stereo, curr2adjsensor, mlp_input, flag,
                self.depth_start, self.depth_end, self.depth_step,
                self.depth_channels, self.sid, self.bias, self.input_h, self.input_w
            )
        cv = self.cost_volumn_net(cv)
        depth = self.depth_conv(torch.cat([depth, cv], dim=1))
        return torch.cat([depth, context], dim=1)


class StereoViewTransformer(nn.Module):
    def __init__(self, in_channels=256, out_channels=80, depth_num=88, aspp_mid_channels=96,
                 depth_start=1.0, depth_end=45.0, depth_step=0.5, sid=0, bias=5.0,
                 input_h=256, input_w=704):
        super().__init__()
        self.D = depth_num
        self.out_channels = out_channels
        self.depth_net = StereoDepthNet(
            in_channels, in_channels, out_channels, depth_num, aspp_mid_channels,
            depth_start, depth_end, depth_step, sid, bias, input_h, input_w
        )

    def forward(self, x, cam_params, prev_stereo, curr_stereo, curr2adjsensor, flag,
                ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
                bev_h=200, bev_w=200):
        x = self.depth_net(x, cam_params, prev_stereo, curr_stereo, curr2adjsensor, flag)
        depth = x[:, :self.D].softmax(dim=1)
        feat = x[:, self.D:self.D + self.out_channels].permute(0, 2, 3, 1).contiguous()
        bev = _BEVPoolV2Op.apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                                 interval_starts, interval_lengths, bev_h, bev_w, 1)
        return bev.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# Exact SwinTransformer Backbone (BEVDet/mmdet3d/models/backbones/swin.py)
# ONNX opset-13 / TRT 8.5 friendly: Slice+Concat cyclic shift, Reshape+Transpose PatchMerging
# ---------------------------------------------------------------------------
def _cyclic_shift_2d(x, shift_h, shift_w):
    H, W = x.shape[1], x.shape[2]
    sh = (-shift_h) % H
    sw = (-shift_w) % W
    if sh != 0:
        x = torch.cat([x[:, sh:, :, :], x[:, :sh, :, :]], dim=1)
    if sw != 0:
        x = torch.cat([x[:, :, sw:, :], x[:, :, :sw, :]], dim=2)
    return x


def _build_swin_attn_mask_np(H_pad: int, W_pad: int, ws: int, shift: int) -> np.ndarray:
    img_mask = np.zeros((1, H_pad, W_pad, 1), dtype=np.float32)
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    cnt = 0
    for hs in h_slices:
        for ws_s in w_slices:
            img_mask[:, hs, ws_s, :] = cnt
            cnt += 1
    nh, nw = H_pad // ws, W_pad // ws
    mw = img_mask.reshape(1, nh, ws, nw, ws, 1).transpose(0, 1, 3, 2, 4, 5).reshape(nh * nw, ws * ws)
    diff = mw[:, :, None] - mw[:, None, :]
    return np.where(diff != 0, -100.0, 0.0).astype(np.float32)


class SwinPatchEmbed(nn.Module):
    def __init__(self, in_channels=3, embed_dims=128, patch_size=4):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, embed_dims, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, x):
        x = self.projection(x)
        dh, dw = x.shape[2], x.shape[3]
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x, (dh, dw)


class SwinPatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        self.stride = stride
        sample_dim = stride * stride * in_channels
        self.norm = nn.LayerNorm(sample_dim)
        self.reduction = nn.Linear(sample_dim, out_channels, bias=False)

    def forward(self, x, hw_shape):
        B, _, C = x.shape
        H, W = hw_shape
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        if (H % self.stride != 0) or (W % self.stride != 0):
            x = F.pad(x, (0, W % self.stride, 0, H % self.stride))
        H2, W2 = x.shape[2] // 2, x.shape[3] // 2
        # Bit-for-bit identical to nn.Unfold(kernel_size=2, stride=2).transpose(1, 2)
        x = x.view(B, C, H2, 2, W2, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, H2 * W2, 4 * C)
        x = self.reduction(self.norm(x))
        return x, ((H + 1) // 2, (W + 1) // 2)


class SwinWindowMSA(nn.Module):
    def __init__(self, embed_dims, num_heads, window_size):
        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = (window_size, window_size)
        self.num_heads = num_heads
        self.scale = (embed_dims // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        Wh, Ww = self.window_size
        seq1 = torch.arange(0, (2 * Ww - 1) * Wh, 2 * Ww - 1)
        seq2 = torch.arange(0, Ww, 1)
        rel_index_coords = (seq1[:, None] + seq2[None, :]).reshape(1, -1)
        rel_position_index = (rel_index_coords + rel_index_coords.T).flip(1).contiguous()
        self.register_buffer("relative_position_index", rel_position_index)
        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=True)
        self.proj = nn.Linear(embed_dims, embed_dims, bias=True)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, self.num_heads
        ).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(B, self.num_heads, N, N)
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class SwinShiftWindowMSA(nn.Module):
    def __init__(self, embed_dims, num_heads, window_size, shift_size=0):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.w_msa = SwinWindowMSA(embed_dims, num_heads, window_size)

    def window_partition(self, x):
        B, H, W, C = x.shape
        ws = self.window_size
        return x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)

    def window_reverse(self, windows, H, W, B):
        ws = self.window_size
        return windows.view(B, H // ws, W // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)

    def forward(self, query, hw_shape):
        B, _, C = query.shape
        H, W = hw_shape
        ws = self.window_size
        query = query.view(B, H, W, C)
        pad_r = (ws - W % ws) % ws
        pad_b = (ws - H % ws) % ws
        if pad_r > 0 or pad_b > 0:
            query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = H + pad_b, W + pad_r

        if self.shift_size > 0:
            shifted_query = _cyclic_shift_2d(query, -self.shift_size, -self.shift_size)
            mask_np = _build_swin_attn_mask_np(H_pad, W_pad, ws, self.shift_size)
            attn_mask = torch.from_numpy(mask_np).to(device=query.device, dtype=query.dtype)
        else:
            shifted_query = query
            attn_mask = None

        q_win = self.window_partition(shifted_query).view(-1, ws * ws, C)
        attn_win = self.w_msa(q_win, mask=attn_mask).view(-1, ws, ws, C)
        shifted_x = self.window_reverse(attn_win, H_pad, W_pad, B)
        if self.shift_size > 0:
            x = _cyclic_shift_2d(shifted_x, self.shift_size, self.shift_size)
        else:
            x = shifted_x
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()
        return x.view(B, H * W, C)


class SwinFFN(nn.Module):
    def __init__(self, embed_dims, ff_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(embed_dims, ff_channels), nn.GELU()),
            nn.Linear(ff_channels, embed_dims),
        )

    def forward(self, x, identity):
        return self.layers(x) + identity


class SwinBlock(nn.Module):
    def __init__(self, embed_dims, num_heads, ff_channels, window_size=12, shift=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims)
        self.attn = SwinShiftWindowMSA(embed_dims, num_heads, window_size, window_size // 2 if shift else 0)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = SwinFFN(embed_dims, ff_channels)

    def forward(self, x, hw_shape):
        x = x + self.attn(self.norm1(x), hw_shape)
        return self.ffn(self.norm2(x), identity=x)


class SwinStage(nn.Module):
    def __init__(self, embed_dims, num_heads, ff_channels, depth, window_size=12, downsample=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(embed_dims, num_heads, ff_channels, window_size, shift=(i % 2 == 1))
            for i in range(depth)
        ])
        self.downsample = downsample

    def forward(self, x, hw_shape):
        for blk in self.blocks:
            x = blk(x, hw_shape)
        if self.downsample is not None:
            x_down, down_hw = self.downsample(x, hw_shape)
            return x_down, down_hw, x, hw_shape
        return x, hw_shape, x, hw_shape


class SwinTransformerBackbone(nn.Module):
    def __init__(self, embed_dims=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
                 window_size=12, out_indices=(2, 3), return_stereo_feat=True):
        super().__init__()
        self.out_indices = out_indices
        self.return_stereo_feat = return_stereo_feat
        self.patch_embed = SwinPatchEmbed(3, embed_dims, patch_size=4)
        self.stages = nn.ModuleList()
        in_c = embed_dims
        self.num_features = [embed_dims * (2 ** i) for i in range(len(depths))]
        for i in range(len(depths)):
            ds = SwinPatchMerging(in_c, 2 * in_c, stride=2) if i < len(depths) - 1 else None
            self.stages.append(SwinStage(in_c, num_heads[i], 4 * in_c, depths[i], window_size, ds))
            if ds is not None:
                in_c = 2 * in_c
        for i in out_indices:
            setattr(self, f"norm{i}", nn.LayerNorm(self.num_features[i]))

    def forward(self, x):
        x, hw = self.patch_embed(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x, hw, out, out_hw = stage(x, hw)
            if i == 0 and self.return_stereo_feat:
                s_out = out.view(-1, out_hw[0], out_hw[1], self.num_features[i]).permute(0, 3, 1, 2).contiguous()
                outs.append(s_out)
            if i in self.out_indices:
                norm = getattr(self, f"norm{i}")
                n_out = norm(out).view(-1, out_hw[0], out_hw[1], self.num_features[i]).permute(0, 3, 1, 2).contiguous()
                outs.append(n_out)
        return outs


class BEVOCCHead2D_V2(nn.Module):
    def __init__(self, in_dim=128, out_dim=128, Dz=16, num_classes=18):
        super().__init__()
        self.Dz = Dz
        self.num_classes = num_classes
        self.final_conv = ConvModuleWrapper(in_dim, out_dim, 3, padding=1, bias=True)
        self.predicter = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.Softplus(),
            nn.Linear(out_dim * 2, num_classes * Dz),
        )

    def forward(self, x):
        # Exact FlashOCC BEVOCCHead2D_V2 topology (detected automatically by fuse_occhead_onnx.py)
        occ_pred = self.final_conv(x).permute(0, 3, 2, 1)  # [B, W, H, C]
        bs, W, H, _ = occ_pred.shape
        occ_pred = self.predicter(occ_pred)
        occ_pred = occ_pred.view(bs, W, H, self.Dz, self.num_classes)
        return occ_pred.argmax(dim=-1)


class SeparateHead(nn.Module):
    def __init__(self, in_channels=64, head_conv=64, final_kernel=3, num_cls=10):
        super().__init__()
        heads = {"reg": 2, "height": 1, "dim": 3, "rot": 2, "vel": 2, "heatmap": num_cls}
        for name, out_c in heads.items():
            setattr(self, name, nn.Sequential(
                ConvModuleWrapper(in_channels, head_conv, final_kernel, padding=final_kernel // 2,
                                  bias=False, with_bn=True, with_relu=True),
                nn.Conv2d(head_conv, out_c, final_kernel, padding=final_kernel // 2, bias=True),
            ))

    def forward(self, x):
        return {k: getattr(self, k)(x) for k in ("reg", "height", "dim", "rot", "vel", "heatmap")}


class AuxCenternessHead(nn.Module):
    def __init__(self, in_channels=128, share_conv_channel=64, num_cls=10):
        super().__init__()
        self.shared_conv = ConvModuleWrapper(
            in_channels, share_conv_channel, 3, padding=1, bias=False, with_bn=True, with_relu=True
        )
        self.task_heads = nn.ModuleList([SeparateHead(share_conv_channel, 64, 3, num_cls)])

    def forward(self, x):
        x = self.shared_conv(x)
        return self.task_heads[0](x)


# ---------------------------------------------------------------------------
# Full Exportable Models
# ---------------------------------------------------------------------------
class FlashOCCM0Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_backbone = ResNet50Backbone(out_indices=(2, 3))
        self.img_neck = CustomFPN(in_channels=(1024, 2048), out_channels=256, out_ids=(0,))
        self.img_view_transformer = SimpleViewTransformer(256, 64, depth_num=44)
        self.img_bev_encoder_backbone = CustomResNetBEV(64, (2, 2, 2), (128, 256, 512), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(640, 128)
        self.occ_head = BEVOCCHead2D_V2(128, 128, Dz=16, num_classes=18)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths):
        x = self.img_neck(self.img_backbone(img))[0]
        bev = self.img_view_transformer(x, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths)
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
        return self.occ_head(bev)


class BEVDepthPanoModel(nn.Module):
    def __init__(self, export_mode="panoptic"):
        super().__init__()
        self.export_mode = export_mode
        self.img_backbone = ResNet50Backbone(out_indices=(2, 3))
        self.img_neck = CustomFPN(in_channels=(1024, 2048), out_channels=256, out_ids=(0,))
        self.img_view_transformer = BEVDepthViewTransformer(256, 64, depth_num=44, aspp_mid_channels=96)
        self.img_bev_encoder_backbone = CustomResNetBEV(64, (2, 2, 2), (128, 256, 512), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(640, 128)
        self.occ_head = BEVOCCHead2D_V2(128, 128, Dz=16, num_classes=18)
        self.aux_centerness_head = AuxCenternessHead(128, 64, num_cls=10)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, cam_params):
        x = self.img_neck(self.img_backbone(img))[0]
        bev = self.img_view_transformer(
            x, cam_params, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths
        )
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
        cls_occ_label = self.occ_head(bev)
        heads = self.aux_centerness_head(bev)
        if self.export_mode == "panoptic":
            # PanopticPostprocessGPU consumes: cls_occ_label, inst_center (sigmoid heatmap [1,10,H,W]), inst_offset ([1,2,H,W])
            inst_center = torch.sigmoid(heads["heatmap"])
            inst_offset = heads["reg"]
            return cls_occ_label, inst_center, inst_offset
        elif self.export_mode == "joint":
            return (
                heads["reg"], heads["height"], heads["dim"], heads["rot"], heads["vel"], heads["heatmap"],
                cls_occ_label,
            )
        return cls_occ_label


class FlashOCCM2StereoModel(nn.Module):
    """M2: FlashOCC-R50-4D-Stereo (256x704, SID D=88, 2-frame BEVStereo4D)."""
    def __init__(self):
        super().__init__()
        self.img_backbone = ResNet50Backbone(out_indices=(0, 2, 3))
        self.img_neck = CustomFPN(in_channels=(1024, 2048), out_channels=256, out_ids=(0,))
        self.img_view_transformer = StereoViewTransformer(
            in_channels=256, out_channels=80, depth_num=88, aspp_mid_channels=96,
            depth_start=1.0, depth_end=45.0, depth_step=0.5, sid=1, bias=5.0,
            input_h=256, input_w=704
        )
        self.pre_process_net = CustomResNetBEV(80, (1,), (80,), (1,))
        self.img_bev_encoder_backbone = CustomResNetBEV(160, (2, 2, 2), (160, 320, 640), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(800, 256)
        self.occ_head = BEVOCCHead2D_V2(256, 256, Dz=16, num_classes=18)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
                cam_params, adj_feats, transforms, flag, prev_stereo_feat, curr2adjsensor):
        b_outs = self.img_backbone(img)
        curr_stereo_feat = b_outs[0]
        x = self.img_neck([b_outs[1], b_outs[2]])[0]
        bev = self.img_view_transformer(
            x, cam_params, prev_stereo_feat, curr_stereo_feat, curr2adjsensor, flag,
            ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths
        )
        curr_bevfeat = self.pre_process_net(bev)[0]
        aligned_adj = _AlignBEVOp.apply(adj_feats, transforms)
        # BEVStereo4D temporal channel order: [adj, curr] (curr_first=0)
        bev_cat = _GatherBEVOp.apply(aligned_adj, curr_bevfeat, flag, 0)
        bev_enc = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev_cat))
        cls_occ_label = self.occ_head(bev_enc)
        return cls_occ_label, curr_bevfeat, curr_stereo_feat


class FlashOCCM3SwinStereoModel(nn.Module):
    """M3: FlashOCC-SwinB-4D-Stereo (512x1408, Linear D=88, 2-frame BEVStereo4D)."""
    def __init__(self):
        super().__init__()
        self.img_backbone = SwinTransformerBackbone(
            embed_dims=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
            window_size=12, out_indices=(2, 3), return_stereo_feat=True
        )
        self.img_neck = FPN_LSS(1536, 512, scale_factor=2, input_feature_index=(0, 1), extra_upsample=None)
        self.img_view_transformer = StereoViewTransformer(
            in_channels=512, out_channels=80, depth_num=88, aspp_mid_channels=96,
            depth_start=1.0, depth_end=45.0, depth_step=0.5, sid=0, bias=5.0,
            input_h=512, input_w=1408
        )
        self.pre_process_net = CustomResNetBEV(80, (1,), (80,), (1,))
        self.img_bev_encoder_backbone = CustomResNetBEV(160, (2, 2, 2), (160, 320, 640), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(800, 256)
        self.occ_head = BEVOCCHead2D_V2(256, 256, Dz=16, num_classes=18)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
                cam_params, adj_feats, transforms, flag, prev_stereo_feat, curr2adjsensor):
        b_outs = self.img_backbone(img)
        curr_stereo_feat = b_outs[0]
        x = self.img_neck([b_outs[1], b_outs[2]])
        bev = self.img_view_transformer(
            x, cam_params, prev_stereo_feat, curr_stereo_feat, curr2adjsensor, flag,
            ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths
        )
        curr_bevfeat = self.pre_process_net(bev)[0]
        aligned_adj = _AlignBEVOp.apply(adj_feats, transforms)
        # BEVStereo4D temporal channel order: [adj, curr] (curr_first=0)
        bev_cat = _GatherBEVOp.apply(aligned_adj, curr_bevfeat, flag, 0)
        bev_enc = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev_cat))
        cls_occ_label = self.occ_head(bev_enc)
        return cls_occ_label, curr_bevfeat, curr_stereo_feat


class BEVDetR50Model(nn.Module):
    """BEVDet-R50 (1f, 256x704, D=59, 128x128 BEV, 1-task 10-class CenterHead)."""
    def __init__(self):
        super().__init__()
        self.img_backbone = ResNet50Backbone(out_indices=(2, 3))
        self.img_neck = CustomFPN(in_channels=(1024, 2048), out_channels=256, out_ids=(0,))
        self.img_view_transformer = SimpleViewTransformer(256, 64, depth_num=59)
        self.img_bev_encoder_backbone = CustomResNetBEV(64, (2, 2, 2), (128, 256, 512), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(640, 256)
        self.pts_bbox_head = AuxCenternessHead(256, 64, num_cls=10)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths):
        x = self.img_neck(self.img_backbone(img))[0]
        bev = self.img_view_transformer(
            x, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, bev_h=128, bev_w=128
        )
        bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
        heads = self.pts_bbox_head(bev)
        return heads["reg"], heads["height"], heads["dim"], heads["rot"], heads["vel"], heads["heatmap"]


class BEVDetR504DModel(nn.Module):
    """BEVDet4D-R50 (2f temporal, 256x704, D=59, C=80, 128x128 BEV, 1-task 10-class CenterHead)."""
    def __init__(self):
        super().__init__()
        self.img_backbone = ResNet50Backbone(out_indices=(2, 3))
        self.img_neck = CustomFPN(in_channels=(1024, 2048), out_channels=256, out_ids=(0,))
        self.img_view_transformer = SimpleViewTransformer(256, 80, depth_num=59)
        self.pre_process_net = CustomResNetBEV(80, (2,), (80,), (1,))
        self.img_bev_encoder_backbone = CustomResNetBEV(160, (2, 2, 2), (160, 320, 640), (2, 2, 2))
        self.img_bev_encoder_neck = FPN_LSS(800, 256)
        self.pts_bbox_head = AuxCenternessHead(256, 64, num_cls=10)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
                adj_feats, transforms, flag):
        x = self.img_neck(self.img_backbone(img))[0]
        bev = self.img_view_transformer(
            x, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, bev_h=128, bev_w=128
        )
        curr_bevfeat = self.pre_process_net(bev)[0]
        aligned_adj = _AlignBEVOp.apply(adj_feats, transforms)
        # BEVDet4D temporal channel order: [curr, adj] (curr_first=1)
        bev_cat = _GatherBEVOp.apply(aligned_adj, curr_bevfeat, flag, 1)
        bev_enc = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev_cat))
        heads = self.pts_bbox_head(bev_enc)
        return (
            heads["reg"], heads["height"], heads["dim"], heads["rot"], heads["vel"], heads["heatmap"],
            curr_bevfeat,
        )


def export_model(arch: str, ckpt_path: str, out_onnx: str, do_fuse: bool):
    sd_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd_raw.get("state_dict", sd_raw)

    img_h, img_w = (512, 1408) if arch == "flashocc_m3_swin_stereo" else (256, 704)
    dummy_img = torch.zeros((6, 3, img_h, img_w), dtype=torch.float32)
    dummy_rd = torch.arange(16, dtype=torch.int32)
    dummy_rf = torch.arange(16, dtype=torch.int32)
    dummy_rb = torch.arange(16, dtype=torch.int32)
    dummy_is = torch.arange(8, dtype=torch.int32)
    dummy_il = torch.ones(8, dtype=torch.int32)

    inputs = [dummy_img, dummy_rd, dummy_rf, dummy_rb, dummy_is, dummy_il]
    input_names = ["img", "ranks_depth", "ranks_feat", "ranks_bev", "interval_starts", "interval_lengths"]
    dynamic_axes = {
        "ranks_depth": {0: "M"},
        "ranks_feat": {0: "M"},
        "ranks_bev": {0: "M"},
        "interval_starts": {0: "N"},
        "interval_lengths": {0: "N"},
    }

    if arch == "flashocc_m0":
        model = FlashOCCM0Model().eval()
        output_names = ["cls_occ_label"]
    elif arch in ("bevdepth_pano", "bevdepth_pano_joint"):
        mode = "panoptic" if arch == "bevdepth_pano" else "joint"
        model = BEVDepthPanoModel(export_mode=mode).eval()
        inputs.append(torch.zeros((1, 6, 27), dtype=torch.float32))
        input_names.append("cam_params")
        if mode == "panoptic":
            output_names = ["cls_occ_label", "inst_center", "inst_offset"]
        else:
            output_names = ["reg_0", "height_0", "dim_0", "rot_0", "vel_0", "heatmap_0", "cls_occ_label"]
    elif arch in ("flashocc_m2_stereo", "flashocc_m3_swin_stereo"):
        if arch == "flashocc_m2_stereo":
            model = FlashOCCM2StereoModel().eval()
            stereo_shape = (6, 256, 64, 176)
        else:
            model = FlashOCCM3SwinStereoModel().eval()
            stereo_shape = (6, 128, 128, 352)
        inputs.extend([
            torch.zeros((1, 6, 27), dtype=torch.float32),
            torch.zeros((1, 1, 80, 200, 200), dtype=torch.float32),
            torch.tensor([[[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]], dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros(stereo_shape, dtype=torch.float32),
            torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 6, 1, 1),
        ])
        input_names.extend([
            "cam_params", "adj_feats", "transforms", "flag", "prev_stereo_feat", "curr2adjsensor"
        ])
        output_names = ["cls_occ_label", "curr_bevfeat", "curr_stereo_feat"]
    elif arch == "bevdet_r50":
        model = BEVDetR50Model().eval()
        output_names = ["reg_0", "height_0", "dim_0", "rot_0", "vel_0", "heatmap_0"]
    elif arch == "bevdet_r50_4d":
        model = BEVDetR504DModel().eval()
        inputs.extend([
            torch.zeros((1, 1, 80, 128, 128), dtype=torch.float32),
            torch.tensor([[[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]], dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.int32),
        ])
        input_names.extend(["adj_feats", "transforms", "flag"])
        output_names = ["reg_0", "height_0", "dim_0", "rot_0", "vel_0", "heatmap_0", "curr_bevfeat"]
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"[Standalone Export] Loaded {ckpt_path} with strict=True (missing={len(missing)}, unexpected={len(unexpected)})")

    out_p = Path(out_onnx)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            tuple(inputs),
            str(out_p),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=13,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"[Standalone Export] Saved ONNX: {out_p} (inputs={input_names}, outputs={output_names})")

    if do_fuse:
        fused_p = str(out_p.with_name(out_p.stem + "_fused_occhead.onnx"))
        fuse_occhead(str(out_p), fused_p)


def main():
    parser = argparse.ArgumentParser(description="Zero-MMCV standalone checkpoint -> TRT_BEV_OCC ONNX exporter")
    parser.add_argument(
        "--arch",
        required=True,
        choices=["flashocc_m0", "bevdepth_pano", "bevdepth_pano_joint",
                 "flashocc_m2_stereo", "flashocc_m3_swin_stereo",
                 "bevdet_r50", "bevdet_r50_4d"],
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-onnx", required=True)
    parser.add_argument("--fuse-occhead", action="store_true")
    args = parser.parse_args()
    export_model(args.arch, args.checkpoint, args.out_onnx, args.fuse_occhead)


if __name__ == "__main__":
    main()
