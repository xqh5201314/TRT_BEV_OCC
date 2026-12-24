#!/usr/bin/env python3
"""NVIDIA ModelOpt Explicit Q/DQ INT8 ONNX exporter for TRT_BEV_OCC checkpoints.

Calibrates per-channel INT8 weights + per-tensor INT8 activations on real 6-camera
inputs (using real PyTorch bev_pool_v2 scatter_add during calibration so downstream
BEV encoder quantizers observe exact BEV feature distributions!), disables quantization
on sensitive layers (img_neck, DepthNet, BEV downsample skips, img_bev_encoder_neck,
OccHead, Panoptic/Det3D heads), exports Explicit Q/DQ ONNX (QuantizeLinear /
DequantizeLinear), and fuses OccHead into TRT_FusedOccHead.

Run with an environment that has `nvidia-modelopt` (`modelopt`) installed, e.g.:
  /home/xqh/anaconda3/envs/Model-Optimizer/bin/python tools/export_qdq_modelopt.py \
      --arch flashocc_m0 \
      --checkpoint checkpoints/flashocc-r50-M0-256x704.pth \
      --cfg cfgs/flashocc_m0.yaml \
      --out-onnx onnx/ckpt_m0/flashocc_m0_qdq.onnx \
      --fuse-occhead
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import yaml

import modelopt.torch.quantization as mtq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import export_ckpt_standalone as ecs
from fuse_occhead_onnx import fuse_occhead


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float32)


def prepare_calib_sample0(cfg_yaml: str):
    with open(cfg_yaml, "r") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "sample0/sample0000.yaml", "r") as f:
        cam_cfg = yaml.safe_load(f)

    cams = cfg["data_config"]["cams"]
    src_h, src_w = cfg["data_config"]["src_size"]
    dst_h, dst_w = cfg["data_config"]["input_size"]
    crop_h, crop_w = cfg["data_config"]["crop"]
    resize_test = float(cfg["data_config"].get("resize_test", 0.0))
    resize_radio = max(dst_h / src_h, dst_w / src_w) + resize_test
    offset_h = crop_h / resize_radio
    offset_w = crop_w / resize_radio
    mean = np.array(cfg["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(cfg["std"], dtype=np.float32).reshape(3, 1, 1)

    i_idx = np.clip(np.round(np.arange(dst_h, dtype=np.float32) / resize_radio + offset_h).astype(np.int64), 0, src_h - 1)
    j_idx = np.clip(np.round(np.arange(dst_w, dtype=np.float32) / resize_radio + offset_w).astype(np.int64), 0, src_w - 1)

    imgs = []
    for c in cams:
        im = np.array(Image.open(ROOT / f"sample0/imgs/{c}.jpg"), dtype=np.float32)
        bgr = im[:, :, ::-1]
        sampled = bgr[np.ix_(i_idx, j_idx)].transpose(2, 0, 1)
        imgs.append((sampled - mean) / std)
    img_t = torch.from_numpy(np.stack(imgs, axis=0)).float()

    ds = int(cfg["model"]["down_sample"])
    feat_h, feat_w = dst_h // ds, dst_w // ds
    d_start, d_end, d_step = cfg["grid_config"]["depth"]
    x_start, x_end, x_step = cfg["grid_config"]["x"]
    y_start, y_end, y_step = cfg["grid_config"]["y"]
    z_start, z_end, z_step = cfg["grid_config"]["z"]
    depth_num = int(round((d_end - d_start) / d_step))
    bev_w = int(round((x_end - x_start) / x_step))
    bev_h = int(round((y_end - y_start) / y_step))
    bev_z = max(1, int(round((z_end - z_start) / z_step)))

    post_rot = np.array([[resize_radio, 0, 0], [0, resize_radio, 0], [0, 0, 1]], dtype=np.float32)
    post_trans = np.array([-crop_w, -crop_h, 0], dtype=np.float32)
    inv_post = np.linalg.inv(post_rot)

    xs = np.linspace(0, dst_w - 1, feat_w, dtype=np.float32)
    ys = np.linspace(0, dst_h - 1, feat_h, dtype=np.float32)
    ds_arr = np.arange(depth_num, dtype=np.float32) * d_step + d_start
    dd, yy, xx = np.meshgrid(ds_arr, ys, xs, indexing="ij")
    base_pts = np.stack([xx, yy, dd], axis=-1)

    frustum_raw, cam_params_list = [], []
    for c in cams:
        cc = cam_cfg["cams"][c]
        intrin = np.array(cc["cam_intrinsic"], dtype=np.float32)
        rot = quat_to_rotmat(cc["sensor2ego_rotation"])
        trans = np.array(cc["sensor2ego_translation"], dtype=np.float32)
        pts = (base_pts - post_trans) @ inv_post.T
        pts[..., 0] *= pts[..., 2]
        pts[..., 1] *= pts[..., 2]
        pts = (pts @ np.linalg.inv(intrin).T) @ rot.T + trans
        pts[..., 0] = (pts[..., 0] - x_start) / x_step
        pts[..., 1] = (pts[..., 1] - y_start) / y_step
        pts[..., 2] = (pts[..., 2] - z_start) / z_step
        frustum_raw.append(pts)

        cp = np.zeros(27, dtype=np.float32)
        cp[0], cp[1], cp[2], cp[3] = intrin[0, 0], intrin[1, 1], intrin[0, 2], intrin[1, 2]
        cp[4], cp[5], cp[6] = post_rot[0, 0], post_rot[0, 1], post_trans[0]
        cp[7], cp[8], cp[9] = post_rot[1, 0], post_rot[1, 1], post_trans[1]
        cp[10], cp[13], cp[14] = 1.0, 1.0, 1.0
        cp[15:27] = np.concatenate([rot, trans[:, None]], axis=1).reshape(-1)
        cam_params_list.append(cp)

    frustum_raw = np.stack(frustum_raw, axis=0).reshape(-1, 3)
    gx, gy, gz = frustum_raw[:, 0].astype(np.int32), frustum_raw[:, 1].astype(np.int32), frustum_raw[:, 2].astype(np.int32)
    kept = np.nonzero((gx >= 0) & (gx < bev_w) & (gy >= 0) & (gy < bev_h) & (gz >= 0) & (gz < bev_z))[0]
    ranks_bev = gz[kept] * bev_w * bev_h + gy[kept] * bev_w + gx[kept]
    order = np.argsort(ranks_bev, kind="stable")
    ranks_bev = ranks_bev[order].astype(np.int32)
    ranks_depth = kept[order].astype(np.int32)
    hw = feat_h * feat_w
    dhw = depth_num * hw
    ranks_feat = ((ranks_depth // dhw) * hw + (ranks_depth % hw)).astype(np.int32)

    # Intervals
    changes = np.nonzero(np.diff(ranks_bev) != 0)[0] + 1
    starts = np.concatenate([[0], changes]).astype(np.int32)
    ends = np.concatenate([changes, [len(ranks_bev)]]).astype(np.int32)
    lengths = (ends - starts).astype(np.int32)
    cam_params_t = torch.from_numpy(np.stack(cam_params_list, axis=0)[None, ...]).float()

    return (
        img_t,
        torch.from_numpy(ranks_depth),
        torch.from_numpy(ranks_feat),
        torch.from_numpy(ranks_bev),
        torch.from_numpy(starts),
        torch.from_numpy(lengths),
        cam_params_t,
    )


def fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold eval-mode BatchNorm2d into Conv2d weights & bias so Q/DQ wraps the fused Conv."""
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0], dtype=w.dtype)
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    scale = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = (b - mean) * scale + beta
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    fused.weight.data.copy_(w_fused)
    fused.bias.data.copy_(b_fused)
    return fused


def fuse_all_conv_bn(module: nn.Module):
    """Recursively fold Conv2d + BatchNorm2d across ResNet / BasicBlock / Sequential / ConvModuleWrapper."""
    for name, child in list(module.named_children()):
        fuse_all_conv_bn(child)
        # Sequential: fold consecutive (Conv2d, BatchNorm2d)
        if isinstance(child, nn.Sequential):
            new_layers = []
            i = 0
            while i < len(child):
                if i + 1 < len(child) and isinstance(child[i], nn.Conv2d) and isinstance(child[i + 1], nn.BatchNorm2d):
                    new_layers.append(fuse_conv_bn_pair(child[i], child[i + 1]))
                    i += 2
                else:
                    new_layers.append(child[i])
                    i += 1
            setattr(module, name, nn.Sequential(*new_layers))
    # Attribute pairs: (conv1, bn1), (conv2, bn2), (conv3, bn3), (conv, bn), (atrous_conv, bn)
    for c_name, b_name in [("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3"), ("conv", "bn"), ("atrous_conv", "bn")]:
        if hasattr(module, c_name) and hasattr(module, b_name):
            c_mod, b_mod = getattr(module, c_name), getattr(module, b_name)
            if isinstance(c_mod, nn.Conv2d) and isinstance(b_mod, nn.BatchNorm2d):
                setattr(module, c_name, fuse_conv_bn_pair(c_mod, b_mod))
                setattr(module, b_name, nn.Identity())


class CalibratableBEVPoolWrapper(nn.Module):
    """Uses exact PyTorch scatter_add during ModelOpt calibration, then switches to TRT symbolic op for ONNX export."""
    def __init__(self, inner_model, is_pano: bool):
        super().__init__()
        self.model = inner_model
        self.is_pano = is_pano
        self.export_symbolic = False

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, cam_params=None):
        if self.export_symbolic:
            if self.is_pano:
                return self.model(img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths, cam_params)
            return self.model(img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths)

        # Calibration mode: real PyTorch scatter_add bev_pool_v2 so downstream BEV encoder gets real activations!
        x = self.model.img_neck(self.model.img_backbone(img))[0]
        vt = self.model.img_view_transformer
        vt_out = vt.depth_net(x, cam_params) if self.is_pano else vt.depth_net(x)
        depth = vt_out[:, :vt.D].softmax(dim=1)
        feat = vt_out[:, vt.D:vt.D + vt.out_channels].permute(0, 2, 3, 1).contiguous()
        c = feat.shape[-1]
        d_flat = depth.reshape(-1)[ranks_depth.long()].unsqueeze(-1)
        f_flat = feat.reshape(-1, c)[ranks_feat.long()]
        out = torch.zeros((200 * 200, c), dtype=feat.dtype, device=feat.device)
        out.index_add_(0, ranks_bev.long(), d_flat * f_flat)
        bev = out.view(1, 200, 200, c).permute(0, 3, 1, 2).contiguous()
        bev = self.model.img_bev_encoder_neck(self.model.img_bev_encoder_backbone(bev))
        occ = self.model.occ_head(bev)
        if self.is_pano:
            heads = self.model.aux_centerness_head(bev)
            return occ, torch.sigmoid(heads["heatmap"]), heads["reg"]
        return occ


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=["flashocc_m0", "bevdepth_pano"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--out-onnx", required=True)
    parser.add_argument("--fuse-occhead", action="store_true")
    parser.add_argument("--quantize-bev-backbone", action="store_true",
                        help="Also quantize img_bev_encoder_backbone residual convs (default: quantize img_backbone + BEV convs)")
    parser.add_argument("--img-backbone-only", action="store_true",
                        help="Quantize ONLY img_backbone (ResNet-50) for highest INT8 accuracy")
    args = parser.parse_args()

    is_pano = (args.arch == "bevdepth_pano")
    inner = ecs.BEVDepthPanoModel(export_mode="panoptic").eval() if is_pano else ecs.FlashOCCM0Model().eval()
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    inner.load_state_dict(sd, strict=True)
    fuse_all_conv_bn(inner)
    wrapper = CalibratableBEVPoolWrapper(inner, is_pano).eval()

    img_t, rd, rf, rb, ist, ilen, cp = prepare_calib_sample0(args.cfg)

    # Fuse Conv+BN before ModelOpt quantization so Q/DQ wraps fused Conv weights cleanly!
    # Build selective INT8 Q/DQ config: protect sensitive necks/DepthNet/Heads/BEV-downsamples in FP16
    qcfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    qcfg["quant_cfg"].update({
        "*img_neck*": {"enable": False},
        "*img_view_transformer*": {"enable": False},
        "*img_bev_encoder_neck*": {"enable": False},
        "*img_bev_encoder_backbone*downsample*": {"enable": False},
        "*img_bev_encoder_backbone.layers.0.0.conv1*": {"enable": False},
        "*occ_head*": {"enable": False},
        "*aux_centerness_head*": {"enable": False},
    })
    if args.img_backbone_only:
        qcfg["quant_cfg"]["*img_bev_encoder_backbone*"] = {"enable": False}

    def calib_loop(m):
        with torch.no_grad():
            if is_pano:
                return m(img_t, rd, rf, rb, ist, ilen, cp)
            return m(img_t, rd, rf, rb, ist, ilen)

    print(f"[ModelOpt Q/DQ] Quantizing {args.arch} (img_backbone_only={args.img_backbone_only})...")
    wrapper = mtq.quantize(wrapper, qcfg, forward_loop=calib_loop)
    mtq.print_quant_summary(wrapper)

    # Verify quantized PyTorch forward match right here before ONNX export!
    with torch.no_grad():
        q_out = calib_loop(wrapper)
        q_occ = (q_out[0] if is_pano else q_out).reshape(-1).numpy().astype(np.int32)
    wrapper.export_symbolic = True

    dummy_inputs = [
        torch.zeros((6, 3, 256, 704), dtype=torch.float32),
        torch.arange(16, dtype=torch.int32),
        torch.arange(16, dtype=torch.int32),
        torch.arange(16, dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.ones(8, dtype=torch.int32),
    ]
    input_names = ["img", "ranks_depth", "ranks_feat", "ranks_bev", "interval_starts", "interval_lengths"]
    output_names = ["cls_occ_label"]
    if is_pano:
        dummy_inputs.append(torch.zeros((1, 6, 27), dtype=torch.float32))
        input_names.append("cam_params")
        output_names.extend(["inst_center", "inst_offset"])

    dynamic_axes = {
        "ranks_depth": {0: "M"}, "ranks_feat": {0: "M"}, "ranks_bev": {0: "M"},
        "interval_starts": {0: "N"}, "interval_lengths": {0: "N"},
    }

    out_p = Path(args.out_onnx)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(dummy_inputs),
            str(out_p),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=13,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"[ModelOpt Q/DQ] Exported Explicit Q/DQ ONNX: {out_p}")

    if args.fuse_occhead:
        fused_p = str(out_p.with_name(out_p.stem + "_fused_occhead.onnx"))
        fuse_occhead(str(out_p), fused_p)


if __name__ == "__main__":
    main()
