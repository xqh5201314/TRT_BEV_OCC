"""Official Horizon Sparse4D v1 (ResNet-101 Caffe + DCNv2 + FPN + DepthReweight + LinearFusion)
PyTorch model and unified single-engine ONNX wrapper supporting BOTH:
  - H=4 full temporal multi-frame feature queue (max_queue_length=3, masked static graph)
  - H=1 lightweight single-frame mode (zero historical feature buffers)

100% parameter-compatible with `sparse4dv1_r101_H4_release.pth` (1024/1024 keys, 0 missing).
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops


class OnnxModulatedDeformConv2d(torch.autograd.Function):
    @staticmethod
    def symbolic(g, x, offset, mask, weight, stride, padding, dilation, groups, deform_groups):
        return g.op(
            "custom::ModulatedDeformConv2dPlugin",
            x,
            offset,
            mask,
            weight,
            stride_i=list(stride),
            padding_i=list(padding),
            dilation_i=list(dilation),
            groups_i=int(groups),
            deform_groups_i=int(deform_groups),
        )

    @staticmethod
    def forward(ctx, x, offset, mask, weight, stride, padding, dilation, groups, deform_groups):
        if torch.jit.is_tracing():
            return x.new_zeros((x.shape[0], weight.shape[0], offset.shape[2], offset.shape[3]))
        return torchvision.ops.deform_conv2d(
            x.contiguous(),
            offset.contiguous(),
            weight.contiguous(),
            bias=None,
            stride=stride,
            padding=padding,
            dilation=dilation,
            mask=mask.contiguous(),
        )


class ModulatedDeformConv2dPack(nn.Module):
    """Exact replica of mmcv.ops.ModulatedDeformConv2dPack (bias=False for ResNet conv2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        deform_groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = (padding, padding)
        self.dilation = (dilation, dilation)
        self.groups = groups
        self.deform_groups = deform_groups

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        self.conv_offset = nn.Conv2d(
            in_channels,
            deform_groups * 3 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_offset(x)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        y = OnnxModulatedDeformConv2d.apply(
            x,
            offset,
            mask,
            self.weight,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.deform_groups,
        )
        if self.bias is not None:
            y = y + self.bias.reshape(1, -1, 1, 1)
        return y


class CaffeBottleneckDCN(nn.Module):
    """ResNet Bottleneck with style='caffe' (stride on 1x1 conv1) and optional DCNv2 conv2."""

    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        with_dcn: bool = False,
    ):
        super().__init__()
        # style='caffe': stride goes to conv1 (1x1), conv2 (3x3) always has stride=1
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        if with_dcn:
            self.conv2 = ModulatedDeformConv2dPack(
                planes, planes, kernel_size=3, stride=1, padding=1, bias=False
            )
        else:
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet101CaffeDCN(nn.Module):
    """ResNet-101 Caffe with DCNv2 on stages 3 & 4, exact MMDet state_dict naming."""

    def __init__(self, stage_with_dcn=(False, False, True, True)):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=1, with_dcn=stage_with_dcn[0])
        self.layer2 = self._make_layer(128, 4, stride=2, with_dcn=stage_with_dcn[1])
        self.layer3 = self._make_layer(256, 23, stride=2, with_dcn=stage_with_dcn[2])
        self.layer4 = self._make_layer(512, 3, stride=2, with_dcn=stage_with_dcn[3])

    def _make_layer(self, planes: int, blocks: int, stride: int, with_dcn: bool) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4),
            )
        layers = [CaffeBottleneckDCN(self.inplanes, planes, stride=stride, downsample=downsample, with_dcn=with_dcn)]
        self.inplanes = planes * 4
        for _ in range(1, blocks):
            layers.append(CaffeBottleneckDCN(self.inplanes, planes, stride=1, with_dcn=with_dcn))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return (c2, c3, c4, c5)


class _ConvWrapper(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=padding, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FPNv1(nn.Module):
    """MMDet FPN (in=[256,512,1024,2048], out=256, start_level=1, num_outs=4, extra on_output+relu)."""

    def __init__(self, in_channels=(256, 512, 1024, 2048), out_channels=256, start_level=1, num_outs=4):
        super().__init__()
        self.start_level = start_level
        self.num_outs = num_outs
        used = in_channels[start_level:]
        self.lateral_convs = nn.ModuleList([_ConvWrapper(c, out_channels, 1, 1, 0) for c in used])
        self.fpn_convs = nn.ModuleList([_ConvWrapper(out_channels, out_channels, 3, 1, 1) for _ in used])
        for _ in range(num_outs - len(used)):
            self.fpn_convs.append(_ConvWrapper(out_channels, out_channels, 3, 2, 1))

    def forward(self, inputs: Tuple[torch.Tensor, ...]) -> List[torch.Tensor]:
        laterals = [lconv(inputs[i + self.start_level]) for i, lconv in enumerate(self.lateral_convs)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], scale_factor=2.0, mode="nearest")
        outs = [self.fpn_convs[i](laterals[i]) for i in range(len(laterals))]
        # add_extra_convs='on_output', relu_before_extra_convs=True
        for i in range(len(laterals), self.num_outs):
            outs.append(self.fpn_convs[i](F.relu(outs[-1])))
        return outs


class _ScaleParam(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _FFNBlock(nn.Module):
    """Matches mmcv FFN key layout: layers.0.0.{weight,bias}, layers.1.{weight,bias}."""

    def __init__(self, embed_dims: int = 256, feedforward_channels: int = 512):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(
                nn.Linear(embed_dims, feedforward_channels),
                nn.ReLU(inplace=True),
            ),
            nn.Linear(feedforward_channels, embed_dims),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class _MHAWrapper(nn.Module):
    """Matches mmcv MultiheadAttention key layout: attn.{in_proj_weight, in_proj_bias, out_proj}."""

    def __init__(self, embed_dims: int = 256, num_heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0, batch_first=True)

    def forward(self, query: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
        q = query + query_pos
        out, _ = self.attn(q, q, query, need_weights=False)
        return query + out


class LinearFusionModuleV1(nn.Module):
    def __init__(self, embed_dims: int = 256, alpha: float = 0.9, beta: float = 10.0):
        super().__init__()
        self.embed_dims = embed_dims
        self.alpha = alpha
        self.beta = beta
        self.fusion_layer = nn.Linear(embed_dims * 2, embed_dims)

    def forward(self, feature_1: torch.Tensor, feature_2: torch.Tensor, time_interval: torch.Tensor) -> torch.Tensor:
        temp_weight = torch.pow(
            feature_2.new_tensor(self.alpha),
            torch.abs(time_interval * self.beta),
        ).reshape(-1, 1, 1, 1)
        feature_2_w = feature_2 * temp_weight
        return self.fusion_layer(torch.cat([feature_1, feature_2_w], dim=-1))


class DepthReweightModuleV1(nn.Module):
    def __init__(self, embed_dims: int = 256, min_depth: float = 1.0, max_depth: float = 56.0, depth_interval: float = 5.0):
        super().__init__()
        self.min_depth = float(min_depth)
        self.depth_interval = float(depth_interval)
        depths = np.arange(min_depth, max_depth + 1e-5, depth_interval, dtype=np.float32)
        self.max_depth = float(np.max(depths))
        self.register_buffer("depths", torch.from_numpy(depths), persistent=False)
        self.depth_fc = nn.Sequential(
            _FFNBlock(embed_dims, embed_dims),
            _FFNBlock(embed_dims, embed_dims),
            nn.Linear(embed_dims, len(depths)),
        )

    def compute_depth_weights(self, anchor: torch.Tensor) -> torch.Tensor:
        # anchor: [B, Q, 11] -> returns normalized depth weights [B, Q, 1, 12] (weights / scale)
        ref_d = torch.sqrt(
            anchor[..., 0:1] * anchor[..., 0:1] + anchor[..., 1:2] * anchor[..., 1:2] + 1e-12
        ).unsqueeze(-2)
        ref_d = torch.clamp(ref_d, min=self.min_depth + 1e-5, max=self.max_depth - 1e-5)
        weights = 1.0 - torch.abs(ref_d - self.depths) / self.depth_interval  # [B, Q, 1, 12]
        top2 = torch.topk(weights, 2, dim=-1).values  # [B, Q, 1, 2]
        weights = (weights >= top2[..., 1:2]).to(weights.dtype) * weights
        scale = top2[..., 0:1] * top2[..., 0:1] + top2[..., 1:2] * top2[..., 1:2]
        return weights / scale

    def forward(
        self,
        features: torch.Tensor,
        anchor: torch.Tensor,
        prebaked_depth_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dw = prebaked_depth_w if prebaked_depth_w is not None else self.compute_depth_weights(anchor)
        conf = torch.softmax(self.depth_fc(features), dim=-1)  # [B, Q, 13, 12]
        conf = torch.sum(dw * conf, dim=-1, keepdim=True)      # [B, Q, 13, 1]
        return features * conf


class SparseBox3DEncoderV1(nn.Module):
    def __init__(self, embed_dims: int = 256, vel_dims: int = 3):
        super().__init__()
        self.vel_dims = vel_dims

        def _emb(in_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, embed_dims),
                nn.ReLU(inplace=True),
                nn.LayerNorm(embed_dims),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.LayerNorm(embed_dims),
            )

        self.pos_fc = _emb(3)
        self.size_fc = _emb(3)
        self.yaw_fc = _emb(2)
        self.vel_fc = _emb(vel_dims)
        self.output_fc = _emb(embed_dims)

    def forward(self, box_3d: torch.Tensor) -> torch.Tensor:
        out = self.pos_fc(box_3d[..., 0:3]) + self.size_fc(box_3d[..., 3:6]) + self.yaw_fc(box_3d[..., 6:8])
        if self.vel_dims > 0:
            out = out + self.vel_fc(box_3d[..., 8 : 8 + self.vel_dims])
        return self.output_fc(out)


class SparseBox3DKeyPointsGeneratorV1(nn.Module):
    def __init__(self, embed_dims: int = 256, num_learnable_pts: int = 6):
        super().__init__()
        self.num_learnable_pts = num_learnable_pts
        fix = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.45, 0.0, 0.0],
                [-0.45, 0.0, 0.0],
                [0.0, 0.45, 0.0],
                [0.0, -0.45, 0.0],
                [0.0, 0.0, 0.45],
                [0.0, 0.0, -0.45],
            ],
            dtype=np.float32,
        )
        self.register_buffer("fix_scale", torch.from_numpy(fix), persistent=False)
        self.num_pts = len(fix) + num_learnable_pts
        if num_learnable_pts > 0:
            self.learnable_fc = nn.Linear(embed_dims, num_learnable_pts * 3)

    def generate_cur(self, anchor: torch.Tensor, instance_feature: torch.Tensor) -> torch.Tensor:
        bs, num_anchor = anchor.shape[:2]
        size = anchor[..., 3:6].exp().unsqueeze(-2)
        kps = self.fix_scale * size
        if self.num_learnable_pts > 0:
            l_scale = self.learnable_fc(instance_feature).reshape(bs, num_anchor, self.num_learnable_pts, 3).sigmoid() - 0.5
            kps = torch.cat([kps, l_scale * size], dim=-2)
        sin_y = anchor[..., 6:7].unsqueeze(-1)
        cos_y = anchor[..., 7:8].unsqueeze(-1)
        kx, ky, kz = kps[..., 0:1], kps[..., 1:2], kps[..., 2:3]
        rx = cos_y * kx - sin_y * ky
        ry = sin_y * kx + cos_y * ky
        return torch.cat([rx, ry, kz], dim=-1) + anchor[..., :3].unsqueeze(-2)

    @staticmethod
    def project_kps_to_temp(
        key_points: torch.Tensor,
        anchor: torch.Tensor,
        T_cur2temp: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        # key_points: [1, Q, 13, 3], anchor: [1, Q, 11], T_cur2temp: [1, 4, 4], dt: [1]
        vel = anchor[..., 8:11]  # [1, Q, 3]
        shifted = key_points - vel.unsqueeze(-2) * dt.reshape(-1, 1, 1, 1)  # [1, Q, 13, 3]
        rot = T_cur2temp[:, :3, :3]  # [1, 3, 3]
        trans = T_cur2temp[:, :3, 3]  # [1, 3]
        bs, q, num_pts, _ = shifted.shape
        return (
            torch.matmul(shifted.reshape(bs, q * num_pts, 3), rot.transpose(-2, -1)).reshape(bs, q, num_pts, 3)
            + trans.reshape(bs, 1, 1, 3)
        )

    @staticmethod
    def project_anchor_to_temp(
        anchor: torch.Tensor,
        T_cur2temp: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        # ScatterND-free exact replica of v1 blocks.py anchor_projection (preserves [SIN_Y, COS_Y] order!)
        vel = anchor[..., 8:11]  # [1, Q, 3]
        center = anchor[..., 0:3] - vel * dt.reshape(-1, 1, 1)
        rot3 = T_cur2temp[:, :3, :3]
        trans = T_cur2temp[:, :3, 3]
        new_center = torch.matmul(center, rot3.transpose(-2, -1)) + trans.unsqueeze(1)
        size = anchor[..., 3:6]

        # Official v1: temp_anchor[..., [COS_Y, SIN_Y]] = T[:2,:2] @ [COS_Y, SIN_Y]
        r00, r01 = T_cur2temp[:, 0:1, 0:1], T_cur2temp[:, 0:1, 1:2]
        r10, r11 = T_cur2temp[:, 1:2, 0:1], T_cur2temp[:, 1:2, 1:2]
        sin_y, cos_y = anchor[..., 6:7], anchor[..., 7:8]
        new_cos = r00 * cos_y + r01 * sin_y
        new_sin = r10 * cos_y + r11 * sin_y

        new_vel = torch.matmul(vel, rot3.transpose(-2, -1))
        return torch.cat([new_center, size, new_sin, new_cos, new_vel], dim=-1)


class DeformableFeatureAggregationV1(nn.Module):
    def __init__(self, embed_dims: int = 256, num_groups: int = 8, num_levels: int = 4, num_cams: int = 6):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.group_dims = embed_dims // num_groups
        self.num_levels = num_levels
        self.num_cams = num_cams
        self.kps_generator = SparseBox3DKeyPointsGeneratorV1(embed_dims=embed_dims, num_learnable_pts=6)
        self.num_pts = self.kps_generator.num_pts
        self.weights_fc = nn.Linear(embed_dims, num_groups * num_cams * num_levels * self.num_pts)
        self.temp_module = LinearFusionModuleV1(embed_dims=embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def get_weights(self, instance_feature: torch.Tensor, anchor_embed: torch.Tensor) -> torch.Tensor:
        bs, num_anchor = instance_feature.shape[:2]
        return (
            self.weights_fc(instance_feature + anchor_embed)
            .reshape(bs, num_anchor, -1, self.num_groups)
            .softmax(dim=-2)
            .reshape(bs, num_anchor, self.num_cams, self.num_levels, self.num_pts, self.num_groups)
        )

    @staticmethod
    def project_points_qpc(key_points: torch.Tensor, lidar2img: torch.Tensor, image_wh: torch.Tensor) -> torch.Tensor:
        """TRT 8.5 & TRT 10.9 safe 3D->2D projection via pure 3D MatMul + Add -> [B, Q, Pts, Cams, 2]."""
        bs, q, num_pts, _ = key_points.shape
        num_cams = lidar2img.shape[1]
        p_rot = lidar2img[:, :, :3, :3].permute(0, 3, 1, 2).reshape(bs, 3, num_cams * 3)
        p_trans = lidar2img[:, :, :3, 3].reshape(bs, 1, 1, num_cams, 3)
        pts_2d = (
            torch.matmul(key_points.reshape(bs, q * num_pts, 3), p_rot).reshape(bs, q, num_pts, num_cams, 3)
            + p_trans
        )
        pts_uv = pts_2d[..., :2] / torch.clamp(pts_2d[..., 2:3], min=1e-5)
        return pts_uv / image_wh.reshape(bs, 1, 1, num_cams, 2)

    @staticmethod
    def project_points(key_points: torch.Tensor, lidar2img: torch.Tensor, image_wh: torch.Tensor) -> torch.Tensor:
        return DeformableFeatureAggregationV1.project_points_qpc(key_points, lidar2img, image_wh).permute(0, 3, 1, 2, 4)


class SparseBox3DRefinementModuleV1(nn.Module):
    """Official Sparse4D v1 Refinement (refine_yaw=False: adds anchor[:6], predicts yaw[6:8] directly)."""

    def __init__(self, embed_dims: int = 256, output_dim: int = 11, num_cls: int = 10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, output_dim),
            _ScaleParam(output_dim),
        )
        self.cls_layers = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, num_cls),
        )

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        time_interval: torch.Tensor,
        return_cls: bool = False,
    ):
        raw = self.layers(instance_feature + anchor_embed)
        part_pos_size = raw[..., :6] + anchor[..., :6]
        part_yaw = raw[..., 6:8]  # v1 predicts absolute sin_yaw, cos_yaw (scale ~0.86)
        dt = time_interval.reshape(-1, 1, 1)
        part_vel = raw[..., 8:] / dt + anchor[..., 8:]
        out_anchor = torch.cat([part_pos_size, part_yaw, part_vel], dim=-1)
        cls = self.cls_layers(instance_feature) if return_cls else None
        return out_anchor, cls


class _InstanceBankV1(nn.Module):
    def __init__(self, num_anchor: int = 900, embed_dims: int = 256):
        super().__init__()
        self.num_anchor = num_anchor
        self.embed_dims = embed_dims
        self.anchor = nn.Parameter(torch.zeros((num_anchor, 11), dtype=torch.float32))
        self.instance_feature = nn.Parameter(torch.zeros((num_anchor, embed_dims), dtype=torch.float32))


class Sparse4Dv1Head(nn.Module):
    def __init__(self, num_anchor: int = 900, num_decoder: int = 6, embed_dims: int = 256):
        super().__init__()
        self.num_anchor = num_anchor
        self.num_decoder = num_decoder
        self.embed_dims = embed_dims
        self.instance_bank = _InstanceBankV1(num_anchor=num_anchor, embed_dims=embed_dims)
        self.anchor_encoder = SparseBox3DEncoderV1(embed_dims=embed_dims, vel_dims=3)
        self.depth_module = DepthReweightModuleV1(embed_dims=embed_dims)

        self.operation_order = ["gnn", "norm", "deformable", "norm", "ffn", "norm", "refine"] * num_decoder
        layers = []
        for op in self.operation_order:
            if op == "gnn":
                layers.append(_MHAWrapper(embed_dims=embed_dims, num_heads=8))
            elif op == "norm":
                layers.append(nn.LayerNorm(embed_dims))
            elif op == "deformable":
                layers.append(DeformableFeatureAggregationV1(embed_dims=embed_dims))
            elif op == "ffn":
                layers.append(_FFNBlock(embed_dims=embed_dims, feedforward_channels=512))
            elif op == "refine":
                layers.append(SparseBox3DRefinementModuleV1(embed_dims=embed_dims, output_dim=11, num_cls=10))
        self.layers = nn.ModuleList(layers)


class Sparse4Dv1Detector(nn.Module):
    """Exact Sparse4D v1 detector matching all 1024 keys of `sparse4dv1_r101_H4_release.pth`."""

    def __init__(self):
        super().__init__()
        self.img_backbone = ResNet101CaffeDCN(stage_with_dcn=(False, False, True, True))
        self.img_neck = FPNv1(in_channels=(256, 512, 1024, 2048), out_channels=256, start_level=1, num_outs=4)
        self.head = Sparse4Dv1Head(num_anchor=900, num_decoder=6, embed_dims=256)

    def extract_feat(self, img: torch.Tensor) -> List[torch.Tensor]:
        if img.dim() == 5:
            bs, num_cams = img.shape[:2]
            img = img.flatten(0, 1)
        else:
            bs, num_cams = 1, img.shape[0]
        feats = self.img_neck(self.img_backbone(img))
        return [f.reshape(bs, num_cams, f.shape[1], f.shape[2], f.shape[3]) for f in feats]


class UnifiedSparse4Dv1Onnx(nn.Module):
    """Unified single-engine ONNX module for Sparse4D v1 supporting BOTH H=4 and H=1!

    Uses `DeformableAttentionAggrPlugin` with `(Q, Pts)` flattened to `11700 x 1` so v1's
    per-keypoint `DepthReweightModule` & `LinearFusionModule` run with zero 287 MB grid_sample
    materialization and native FP16/FP32 CUDA acceleration!
    """

    def __init__(
        self,
        model: Sparse4Dv1Detector,
        num_cams: int,
        img_h: int,
        img_w: int,
        history_len: int,
        dfa_op,
        explicit_mha_fn,
        flatten_fn,
    ):
        super().__init__()
        assert history_len >= 1, "history_len must be >= 1"
        self.img_backbone = model.img_backbone
        self.img_neck = model.img_neck
        self.head = model.head
        self.num_cams = num_cams
        self.img_h = img_h
        self.img_w = img_w
        self.history_len = int(history_len)
        self.max_queue_len = self.history_len - 1  # 0 for H=1, 3 for H=4
        self._dfa_op = dfa_op
        self._explicit_mha_fn = explicit_mha_fn

        self.num_anchor = int(self.head.num_anchor)
        self.embed_dims = int(self.head.embed_dims)

        with torch.no_grad():
            dev = next(self.img_backbone.parameters()).device
            # Compute static spatial_shapes & scale_start_index without running 26 DCNv2 layers on CPU
            # FPN start_level=1 produces strides [8, 16, 32, 64]
            sp = []
            for s in (8, 16, 32, 64):
                sp.append((img_h // s, img_w // s))
            sp_t = torch.tensor(sp, dtype=torch.int32, device=dev).unsqueeze(0).repeat(num_cams, 1, 1)
            start = (sp_t[..., 0] * sp_t[..., 1]).flatten().cumsum(dim=0, dtype=torch.int32)
            start = torch.cat([start.new_zeros((1,)), start[:-1]]).reshape(num_cams, 4)

        self.num_feat_tokens = int((sp_t[..., 0] * sp_t[..., 1]).sum().item())
        self.register_buffer("spatial_shapes", sp_t)
        self.register_buffer("scale_start_index", start)
        self.register_buffer("init_instance_feature", self.head.instance_bank.instance_feature.detach().unsqueeze(0).clone())
        self.register_buffer("init_anchor", self.head.instance_bank.anchor.detach().unsqueeze(0).clone())

        # Pre-bake Layer 0 all-constant computations (anchor_encoder, gnn_0, norm_0, kps_0, weights_0)
        # in exact PyTorch FP32 so TensorRT 8.5's Myelin constant-folder never sees all-constant
        # Transformer / rotation subgraphs (which it silently miscompiles) and both TRT 8.5 & 10.9
        # skip redundant per-frame Layer-0 GNN/Norm/AnchorEncoder compute!
        with torch.no_grad():
            init_anchor_embed = self.head.anchor_encoder(self.init_anchor).detach().clone()
            q0 = self.init_instance_feature + init_anchor_embed
            feat_gnn0 = self._explicit_mha_fn(
                self.head.layers[0], q0, q0, self.init_instance_feature, identity=self.init_instance_feature
            )
            init_feat_0 = self.head.layers[1](feat_gnn0).detach().clone()
            layer2 = self.head.layers[2]
            init_kps_0 = layer2.kps_generator.generate_cur(self.init_anchor, init_feat_0).detach().clone()
            init_weights_0 = layer2.get_weights(init_feat_0, init_anchor_embed).detach().clone()
            init_depth_w_0 = self.head.depth_module.compute_depth_weights(self.init_anchor).detach().clone()
        self.register_buffer("init_anchor_embed", init_anchor_embed)
        self.register_buffer("init_feat_0", init_feat_0)
        self.register_buffer("init_kps_0", init_kps_0)
        self.register_buffer("init_weights_0", init_weights_0)
        self.register_buffer("init_depth_w_0", init_depth_w_0)

    def _sample_single_frame_dfa(
        self,
        dfa_layer: DeformableFeatureAggregationV1,
        mc_ms_feat: torch.Tensor,
        key_points: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        instance_feature: torch.Tensor,
        lidar2img: torch.Tensor,
        image_wh: torch.Tensor,
        prebaked_weights: Optional[torch.Tensor] = None,
        prebaked_depth_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # key_points: [1, Q, 13, 3], mc_ms_feat: [1, num_feat, 256]
        bs, q_num, num_pts = key_points.shape[:3]
        weights = prebaked_weights if prebaked_weights is not None else dfa_layer.get_weights(instance_feature, anchor_embed)  # [1, Q, 6, 4, 13, 8]
        pts_2d_qpc = dfa_layer.project_points_qpc(key_points, lidar2img, image_wh)  # [1, Q, 13, 6, 2]

        # Merge (Q, Pts) -> Q*Pts with num_pts_eff=1 so DeformableAttentionAggrPlugin returns [1, Q*13, 256]!
        pts_2d_flat = pts_2d_qpc.reshape(bs, q_num * num_pts, 1, self.num_cams, 2)
        weights_flat = (
            weights.permute(0, 1, 4, 2, 3, 5)
            .contiguous()
            .reshape(bs, q_num * num_pts, 1, self.num_cams, dfa_layer.num_levels, dfa_layer.num_groups)
        )
        sampled = self._dfa_op.apply(
            mc_ms_feat, self.spatial_shapes, self.scale_start_index, pts_2d_flat, weights_flat
        )  # [1, Q*13, 256]
        sampled = sampled.reshape(bs, q_num, num_pts, self.embed_dims)
        return self.head.depth_module(sampled, anchor, prebaked_depth_w=prebaked_depth_w)

    def forward(
        self,
        img: torch.Tensor,              # [6, 3, 640, 1600]
        lidar2img: torch.Tensor,        # [1, 6, 4, 4]
        image_wh: torch.Tensor,         # [1, 6, 2]
        time_interval: torch.Tensor,    # [1]
        hist_feats: Optional[torch.Tensor] = None,          # [3, 127500, 256]
        hist_lidar2img: Optional[torch.Tensor] = None,      # [3, 6, 4, 4]
        hist_T_cur2temp: Optional[torch.Tensor] = None,     # [3, 4, 4]
        hist_time_intervals: Optional[torch.Tensor] = None, # [3]
        hist_valid_mask: Optional[torch.Tensor] = None,     # [3] int32 (0 or 1, oldest->newest)
    ):
        if img.dim() == 5:
            img = img.flatten(0, 1)
        feats = self.img_neck(self.img_backbone(img))
        col_feats = [f.reshape(1, self.num_cams, f.shape[1], -1) for f in feats]
        curr_mc_ms_feat = torch.cat(col_feats, dim=-1).permute(0, 1, 3, 2).flatten(1, 2).contiguous()  # [1, 127500, 256]

        # Layer 0 gnn + norm + anchor_encoder are pre-baked in self.init_feat_0 / self.init_anchor_embed!
        instance_feature = self.init_feat_0
        anchor = self.init_anchor
        anchor_embed = self.init_anchor_embed
        zero_dt = torch.zeros_like(time_interval)
        use_hist = self.max_queue_len > 0 and hist_feats is not None

        cls_out = None
        for i in range(2, len(self.head.operation_order)):
            op = self.head.operation_order[i]
            layer = self.head.layers[i]
            if op == "gnn":
                q_in = instance_feature + anchor_embed
                instance_feature = self._explicit_mha_fn(layer, q_in, q_in, instance_feature, identity=instance_feature)
            elif op == "norm" or op == "ffn":
                instance_feature = layer(instance_feature)
            elif op == "deformable":
                key_points = self.init_kps_0 if i == 2 else layer.kps_generator.generate_cur(anchor, instance_feature)  # [1, Q, 13, 3]
                features = torch.zeros(
                    (1, self.num_anchor, layer.num_pts, self.embed_dims),
                    dtype=curr_mc_ms_feat.dtype,
                    device=curr_mc_ms_feat.device,
                )

                if use_hist:
                    has_any_f = torch.zeros((1, 1, 1, 1), dtype=curr_mc_ms_feat.dtype, device=curr_mc_ms_feat.device)
                    for s in range(self.max_queue_len):
                        dt_s = hist_time_intervals[s : s + 1]  # [1]
                        T_s = hist_T_cur2temp[s : s + 1]       # [1, 4, 4]
                        l2i_s = hist_lidar2img[s : s + 1]      # [1, 6, 4, 4]
                        feat_s = hist_feats[s : s + 1]         # [1, 127500, 256]
                        valid_f = (
                            torch.clamp(hist_valid_mask[s : s + 1], min=0, max=1)
                            .to(curr_mc_ms_feat.dtype)
                            .reshape(1, 1, 1, 1)
                        )

                        kps_s = layer.kps_generator.project_kps_to_temp(key_points, anchor, T_s, dt_s)
                        anc_s = layer.kps_generator.project_anchor_to_temp(anchor, T_s, dt_s)
                        anc_emb_s = self.head.anchor_encoder(anc_s)
                        f_s = self._sample_single_frame_dfa(
                            layer, feat_s, kps_s, anc_s, anc_emb_s, instance_feature, l2i_s, image_wh
                        )
                        fused_s = layer.temp_module(features, f_s, dt_s)
                        cand_s = has_any_f * fused_s + (1.0 - has_any_f) * f_s
                        features = valid_f * cand_s + (1.0 - valid_f) * features
                        has_any_f = torch.clamp(has_any_f + valid_f, max=1.0)

                # Current frame (always passed through temp_module with dt=0; when no history, features==0!)
                f_cur = self._sample_single_frame_dfa(
                    layer, curr_mc_ms_feat, key_points, anchor, anchor_embed, instance_feature, lidar2img, image_wh,
                    prebaked_weights=(self.init_weights_0 if i == 2 else None),
                    prebaked_depth_w=(self.init_depth_w_0 if i == 2 else None),
                )
                features = layer.temp_module(features, f_cur, zero_dt)
                agg = features.sum(dim=2)  # [1, Q, 256]
                instance_feature = layer.output_proj(agg) + instance_feature
            elif op == "refine":
                is_last = (i == len(self.head.operation_order) - 1)
                anchor, cls_cur = layer(instance_feature, anchor, anchor_embed, time_interval, return_cls=is_last)
                if is_last:
                    cls_out = cls_cur
                else:
                    anchor_embed = self.head.anchor_encoder(anchor)
            else:
                raise NotImplementedError(f"Unsupported Sparse4Dv1 op: {op}")

        if use_hist:
            return curr_mc_ms_feat, anchor, cls_out
        return anchor, cls_out
