#!/usr/bin/env python3
"""Unified PyTorch (BEVDet / BEVDet4D / Yzichen/FlashOCC) -> TRT_BEV_OCC ONNX exporter.

Supports BOTH 3D Object Detection (BEVDet) and 3D Semantic/Panoptic Occupancy (FlashOCC),
as well as Joint Multi-Task (Det3D + OCC) in a single TensorRT engine:

  Tasks (--task):
    - auto    : Automatically detect pts_bbox_head (det), occ_head (occ), or both (det+occ)
    - occ     : FlashOCC / BEVDetOCC / Panoptic-FlashOCC
    - det     : BEVDet (1f 1-task / 6-task), BEVDet4D, BEVDet4D-Longterm, BEVDet-Stereo
    - det+occ : Joint Multi-Task BEVDet + FlashOCC sharing one backbone & BEV encoder

  Architectures (--arch):
    - single            : Single-frame 2D BEV (BEVDet 1f, M0/M1 FlashOCC 1f, Swin-B 1f)
    - bevdet3d          : Single-frame 3D voxel BEVDetOCC (output_z=Dz + 3D Conv head)
    - 4d                : Temporal 4D / Longterm (BEVDet4D, BEVDet4D-Longterm, FlashOCC-4D/Longterm)
    - 4d-stereo         : Temporal 4D + Stereo (M2/M3 FlashOCC-4D-Stereo, BEVDet-Stereo)
    - bevdet3d-4d-stereo: 3D voxel + Temporal 4D + Stereo (BEVDetOCC-4D-Stereo R50 / Swin-B)
    - panoptic          : Panoptic-FlashOCC (cls_occ_label + inst_center + inst_offset)

The exported ONNX preserves custom TensorRT plugins implemented in this repo:
  - bev_pool_v2       (src/bevpoolv2_plugin.cpp)
  - AlignBEV          (src/alignbev_plugin.cpp)
  - GatherBEV         (src/gatherbev_plugin.cpp)
  - TRT_FusedOccHead  (optional post-export pass via tools/fuse_occhead_onnx.py)

Usage examples:
  # 1) FlashOCC (M0/M1/M2/M3 / 4D / Panoptic)
  python3 tools/export_flashocc_onnx.py \
      --repo /path/to/FlashOCC \
      --config /path/to/FlashOCC/projects/configs/flashocc/flashocc-r50-4d-stereo.py \
      --checkpoint /path/to/ckpts/flashocc-r50-4d-stereo.pth \
      --task auto --arch auto \
      --out-onnx onnx_for_c_trt/flashocc-r50-4d-stereo/model.onnx \
      --out-cfg cfgs/flashocc_r50_4d_stereo_exported.yaml \
      --fuse-occhead

  # 2) BEVDet / BEVDet4D (3D Object Detection)
  python3 tools/export_flashocc_onnx.py \
      --repo /path/to/BEVDet \
      --config /path/to/BEVDet/configs/bevdet/bevdet-r50-4d-cbgs.py \
      --checkpoint /path/to/ckpts/bevdet-r50-4d-cbgs.pth \
      --task det --arch auto \
      --out-onnx onnx_for_c_trt/bevdet4d/model.onnx \
      --out-cfg cfgs/bevdet4d_exported.yaml
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml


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
    def forward(ctx, adj_feats, curr_feat, flag):
        b, n, c, h, w = adj_feats.shape
        return curr_feat.new_zeros((b, (n + 1) * c, h, w))

    @staticmethod
    def symbolic(g, adj_feats, curr_feat, flag):
        return g.op("GatherBEV", adj_feats, curr_feat, flag)


class UnifiedBEVOCCExportWrapper(nn.Module):
    """Wraps any BEVDet / BEVDet4D / FlashOCC detector for unified single-engine TRT ONNX export."""

    DET_HEAD_KEYS = ("reg", "height", "dim", "rot", "vel", "heatmap")

    def __init__(self, model, task: str, arch: str, bev_h: int, bev_w: int, bev_z: int, adj_num: int):
        super().__init__()
        self.model = model
        self.task = task
        self.arch = arch
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_z = bev_z
        self.adj_num = adj_num

    def _extract_img_feat(self, img):
        x = self.model.img_backbone(img)
        if getattr(self.model, "with_img_neck", True) and hasattr(self.model, "img_neck"):
            x = self.model.img_neck(x)
        if isinstance(x, (list, tuple)):
            return x
        return (x,)

    def _view_transform(self, feat_img, ranks_depth, ranks_feat, ranks_bev,
                        interval_starts, interval_lengths,
                        cam_params=None, prev_stereo_feat=None, curr2adjsensor=None):
        vt = self.model.img_view_transformer
        if cam_params is not None and hasattr(vt, "depth_net"):
            try:
                x = vt.depth_net(feat_img, cam_params)
            except TypeError:
                x = vt.depth_net(feat_img)
        else:
            x = vt.depth_net(feat_img)

        d_bins = vt.D
        depth = x[:, :d_bins].softmax(dim=1)
        tran_feat = x[:, d_bins:d_bins + vt.out_channels].permute(0, 2, 3, 1).contiguous()
        bev = _BEVPoolV2Op.apply(
            depth, tran_feat, ranks_depth, ranks_feat, ranks_bev,
            interval_starts, interval_lengths, self.bev_h, self.bev_w, self.bev_z,
        )
        if self.bev_z > 1:
            # [1, Z, H, W, C] -> [1, C, Z, H, W] for 3D Conv BEVDetOCC encoder
            bev = bev.permute(0, 4, 1, 2, 3).contiguous()
        else:
            # [1, H, W, C] -> [1, C, H, W]
            bev = bev.permute(0, 3, 1, 2).contiguous()
        return bev

    def _decode_occ_head(self, bev_feat):
        occ_head = self.model.occ_head
        occ_pred = occ_head(bev_feat)
        if isinstance(occ_pred, dict):
            logits = occ_pred.get("occ_pred", occ_pred.get("semantics"))
        elif isinstance(occ_pred, (list, tuple)):
            logits = occ_pred[0]
        else:
            logits = occ_pred
        cls_occ_label = logits.argmax(dim=-1)
        return cls_occ_label

    def _decode_det_head(self, bev_feat):
        # Standard MMDet3D CenterHead returns list over tasks; each item is [dict] or dict
        raw_outs = self.model.pts_bbox_head([bev_feat])
        det_tensors = []
        for task_out in raw_outs:
            task_dict = task_out[0] if isinstance(task_out, (list, tuple)) else task_out
            for key in self.DET_HEAD_KEYS:
                if key in task_dict:
                    det_tensors.append(task_dict[key])
                elif key == "vel":
                    # Emit zero velocity tensor if model omits vel head
                    reg_t = task_dict["reg"]
                    det_tensors.append(reg_t.new_zeros((reg_t.shape[0], 2, reg_t.shape[2], reg_t.shape[3])))
                else:
                    raise KeyError(f"Expected CenterHead output key '{key}', got {list(task_dict.keys())}")
        return det_tensors

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
                adj_feats=None, transforms=None, flag=None,
                cam_params=None, prev_stereo_feat=None, curr2adjsensor=None):
        img_feats = self._extract_img_feat(img)
        feat_main = img_feats[0]

        curr_bev = self._view_transform(
            feat_main, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths,
            cam_params=cam_params, prev_stereo_feat=prev_stereo_feat, curr2adjsensor=curr2adjsensor,
        )

        # For 3D voxel 4D-Stereo (BEVDetOCC-4D-Stereo), flatten [1, C, Z, H, W] -> [1, C*Z, H, W]
        # so planar 2D ego-motion AlignBEV / GatherBEV warps all Z slices identically, then unflatten.
        curr_bev_out = curr_bev
        if self.arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo") and adj_feats is not None:
            if self.bev_z > 1:
                c_3d = curr_bev.shape[1]
                curr_flat = curr_bev.reshape(1, c_3d * self.bev_z, self.bev_h, self.bev_w)
                curr_bev_out = curr_flat
                aligned_adj = _AlignBEVOp.apply(adj_feats, transforms)
                fused_flat = _GatherBEVOp.apply(aligned_adj, curr_flat, flag)
                bev_in = fused_flat.reshape(1, (self.adj_num + 1) * c_3d, self.bev_z, self.bev_h, self.bev_w)
            else:
                aligned_adj = _AlignBEVOp.apply(adj_feats, transforms)
                bev_in = _GatherBEVOp.apply(aligned_adj, curr_bev, flag)
        else:
            bev_in = curr_bev

        if hasattr(self.model, "img_bev_encoder_backbone") and self.model.img_bev_encoder_backbone is not None:
            x_bev = self.model.img_bev_encoder_backbone(bev_in)
            if hasattr(self.model, "img_bev_encoder_neck") and self.model.img_bev_encoder_neck is not None:
                x_bev = self.model.img_bev_encoder_neck(x_bev)
            if isinstance(x_bev, (list, tuple)):
                x_bev = x_bev[0]
        else:
            x_bev = bev_in

        outputs = []
        if self.task in ("det", "det+occ"):
            outputs.extend(self._decode_det_head(x_bev))
        if self.task in ("occ", "det+occ"):
            outputs.append(self._decode_occ_head(x_bev))
        if self.arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo"):
            outputs.append(curr_bev_out)
        if self.arch in ("4d-stereo", "bevdet3d-4d-stereo"):
            stereo_feat = img_feats[-1] if len(img_feats) > 1 else feat_main
            outputs.append(stereo_feat)
        if self.arch == "panoptic" and hasattr(self.model, "panoptic_head"):
            pan = self.model.panoptic_head(x_bev)
            outputs.extend([pan["center"], pan["offset"]])

        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def detect_task(cfg) -> str:
    has_det = cfg.model.get("pts_bbox_head", None) is not None
    has_occ = cfg.model.get("occ_head", None) is not None
    if has_det and has_occ:
        return "det+occ"
    if has_det:
        return "det"
    return "occ"


def detect_arch(cfg) -> str:
    mtype = cfg.model.get("type", "")
    z_cfg = cfg.model.img_view_transformer.grid_config.get("z", [-1.0, 5.4, 6.4])
    dz = int(round((z_cfg[1] - z_cfg[0]) / z_cfg[2]))
    if "Panoptic" in mtype:
        return "panoptic"
    if "Stereo" in mtype:
        return "bevdet3d-4d-stereo" if dz > 1 else "4d-stereo"
    if "4D" in mtype or cfg.model.get("num_adj", 0) > 0:
        return "4d"
    if dz > 1:
        return "bevdet3d"
    return "single"


def _extract_det_yaml_blocks(cfg):
    head = cfg.model.get("pts_bbox_head", {})
    raw_tasks = head.get("tasks", [])
    tasks_yaml = []
    for t in raw_tasks:
        cnames = list(t.get("class_names", []))
        tasks_yaml.append({
            "num_class": int(t.get("num_class", len(cnames))),
            "class_names": cnames,
        })
    if not tasks_yaml:
        tasks_yaml = [{
            "num_class": 10,
            "class_names": [
                "car", "truck", "construction_vehicle", "bus", "trailer",
                "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
            ],
        }]

    ch_dict = head.get("common_heads", {
        "reg": (2, 2), "height": (1, 2), "dim": (3, 2), "rot": (2, 2), "vel": (2, 2)
    })
    ch_names = []
    ch_vals = []
    for k in ("reg", "height", "dim", "rot", "vel"):
        if k in ch_dict:
            v = ch_dict[k]
            ch_names.append(k)
            ch_vals.append(int(v[0] if isinstance(v, (list, tuple)) else v))

    tc = (cfg.model.get("test_cfg", {}) or {}).get("pts", {}) or cfg.get("test_cfg", {}) or {}
    nms_thr = tc.get("nms_thr", [0.2])
    if not isinstance(nms_thr, (list, tuple)):
        nms_thr = [float(nms_thr)]
    else:
        nms_thr = [float(v) for v in nms_thr]

    rescale = tc.get("nms_rescale_factor", None)
    if rescale is None:
        rescale = [[1.0] * t["num_class"] for t in tasks_yaml]
    else:
        cleaned = []
        for item in rescale:
            if isinstance(item, (list, tuple)):
                cleaned.append([float(x) for x in item])
            else:
                cleaned.append(float(item))
        rescale = cleaned

    test_cfg_yaml = {
        "max_per_img": int(tc.get("max_per_img", 500)),
        "pre_max_size": int(tc.get("pre_max_size", 1000)),
        "post_max_size": int(tc.get("post_max_size", 500 if len(tasks_yaml) == 1 else 83)),
        "score_threshold": float(tc.get("score_threshold", 0.1)),
        "nms_thr": nms_thr,
        "nms_rescale_factor": rescale,
        "post_center_limit_range": [float(v) for v in tc.get("post_center_limit_range", [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0])],
    }
    common_head_yaml = {"names": ch_names, "channels": ch_vals}
    return tasks_yaml, common_head_yaml, test_cfg_yaml


def write_yaml_config(cfg, task: str, arch: str, out_yaml: Path):
    dc = cfg.data_config
    gc = cfg.model.img_view_transformer.grid_config
    ncams = len(dc.get("cams", [])) or 6
    in_h, in_w = dc["input_size"]
    src_h, src_w = dc["src_size"]
    crop_h, crop_w = dc.get("crop", [0, 0])
    down_sample = cfg.model.img_view_transformer.get("downsample", 16)
    bev_c = cfg.model.img_view_transformer.get("out_channels", 64)
    adj_num = int(cfg.model.get("num_adj", 1)) if arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo") else 0

    pred_det3d = task in ("det", "det+occ")
    pred_occ = task in ("occ", "det+occ")

    model_block = {
        "bevpool_channels": int(bev_c),
        "down_sample": int(down_sample),
    }

    doc = {
        "bev_range": [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        "mean": [123.675, 116.28, 103.53],
        "std": [58.395, 57.12, 57.375],
        "use_depth": True,
        "use_adj": arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo"),
        "use_stereo": arch in ("4d-stereo", "bevdet3d-4d-stereo"),
        "pred_det3d": pred_det3d,
        "pred_occ": pred_occ,
        "pred_panoptic": arch == "panoptic",
        "adj_num": adj_num,
        "transform_size": 6,
        "cam_params_size": 27,
        "sampling": "nearest",
        "data_config": {
            "Ncams": ncams,
            "cams": list(dc.get("cams", [
                "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
                "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
            ])),
            "crop": [int(crop_h), int(crop_w)],
            "input_size": [int(in_h), int(in_w)],
            "src_size": [int(src_h), int(src_w)],
            "resize_test": float(dc.get("resize_test", 0.0)),
        },
        "grid_config": {
            "depth": [float(v) for v in gc["depth"]],
            "x": [float(v) for v in gc["x"]],
            "y": [float(v) for v in gc["y"]],
            "z": [float(v) for v in gc["z"]],
        },
        "model": model_block,
    }

    if pred_det3d:
        tasks_yaml, common_head_yaml, test_cfg_yaml = _extract_det_yaml_blocks(cfg)
        model_block["common_head"] = common_head_yaml
        model_block["tasks"] = tasks_yaml
        doc["test_cfg"] = test_cfg_yaml

    if pred_occ:
        occ_head = cfg.model.get("occ_head", {}) or {}
        occ_num_class = int(occ_head.get("num_classes", 18))
        occ_z = int(occ_head.get("Dz", 16))
        model_block["occ_task"] = {
            "occ_num_class": occ_num_class,
            "occ_z": occ_z,
            "occ_class_names": [
                "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
                "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
                "driveable_surface", "other_flat", "sidewalk", "terrain",
                "manmade", "vegetation", "free",
            ][:occ_num_class],
        }

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    print(f"Wrote matching C++ model config to {out_yaml}")


def main():
    parser = argparse.ArgumentParser(description="Unified BEVDet / FlashOCC -> TRT_BEV_OCC ONNX exporter")
    parser.add_argument("--repo", "--flashocc-repo", dest="repo", required=True,
                        help="Path to cloned BEVDet or Yzichen/FlashOCC repo")
    parser.add_argument("--config", required=True, help="Path to BEVDet/FlashOCC MMDet3D .py config")
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pth checkpoint")
    parser.add_argument("--task", default="auto", choices=["auto", "occ", "det", "det+occ"],
                        help="Task heads to export (auto detects pts_bbox_head / occ_head)")
    parser.add_argument("--arch", default="auto",
                        choices=["auto", "single", "bevdet3d", "4d", "4d-stereo", "bevdet3d-4d-stereo", "panoptic"])
    parser.add_argument("--out-onnx", required=True, help="Output ONNX file path")
    parser.add_argument("--out-cfg", default=None, help="Optional output YAML path for TRT_BEV_OCC")
    parser.add_argument("--fuse-occhead", action="store_true", help="Also fuse OccHead into TRT_FusedOccHead")
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.repo))
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    if getattr(cfg, "plugin", False) and getattr(cfg, "plugin_dir", None):
        import importlib
        plugin_mod = cfg.plugin_dir.rstrip("/").replace("/", ".")
        importlib.import_module(plugin_mod)

    task = detect_task(cfg) if args.task == "auto" else args.task
    arch = detect_arch(cfg) if args.arch == "auto" else args.arch
    print(f"[Unified Export] Task={task}, Architecture={arch}")

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.eval()

    dc = cfg.data_config
    gc = cfg.model.img_view_transformer.grid_config
    ncams = len(dc.get("cams", [])) or 6
    in_h, in_w = dc["input_size"]
    bev_w = int(round((gc["x"][1] - gc["x"][0]) / gc["x"][2]))
    bev_h = int(round((gc["y"][1] - gc["y"][0]) / gc["y"][2]))
    bev_z = max(1, int(round((gc["z"][1] - gc["z"][0]) / gc["z"][2])))
    bev_c = int(cfg.model.img_view_transformer.get("out_channels", 64))
    adj_num = max(1, int(cfg.model.get("num_adj", 1))) if arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo") else 0

    wrapper = UnifiedBEVOCCExportWrapper(model, task, arch, bev_h, bev_w, bev_z, adj_num).eval()

    # Build dummy inputs matching C++ TRT_FlashOcc binding names
    dummy_img = torch.zeros((ncams, 3, in_h, in_w), dtype=torch.float32)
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

    output_names = []
    if task in ("det", "det+occ"):
        num_tasks = len(cfg.model.pts_bbox_head.tasks)
        for ti in range(num_tasks):
            for key in UnifiedBEVOCCExportWrapper.DET_HEAD_KEYS:
                output_names.append(f"{key}_{ti}")
    if task in ("occ", "det+occ"):
        output_names.append("cls_occ_label")

    if arch in ("4d", "4d-stereo", "bevdet3d-4d-stereo"):
        temporal_c = bev_c * bev_z
        inputs.extend([
            torch.zeros((1, adj_num, temporal_c, bev_h, bev_w), dtype=torch.float32),
            torch.zeros((1, adj_num, 6), dtype=torch.float32),
            torch.ones((1, 1), dtype=torch.int32),
        ])
        input_names.extend(["adj_feats", "transforms", "flag"])
        output_names.append("curr_bevfeat")

    # BEVDepth / Stereo4D cam_params support
    vt_type = cfg.model.img_view_transformer.get("type", "")
    needs_cam_params = (arch in ("4d-stereo", "bevdet3d-4d-stereo")) or ("Depth" in vt_type) or ("Stereo" in vt_type)
    if needs_cam_params:
        inputs.append(torch.zeros((1, ncams, 27), dtype=torch.float32))
        input_names.append("cam_params")

    if arch in ("4d-stereo", "bevdet3d-4d-stereo"):
        stereo_ds = int(cfg.model.get("stereo_downsample", 4))
        stereo_c = int(cfg.model.get("stereo_channels", 64))
        inputs.extend([
            torch.zeros((ncams, stereo_c, in_h // stereo_ds, in_w // stereo_ds), dtype=torch.float32),
            torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, ncams, 1, 1),
        ])
        input_names.extend(["prev_stereo_feat", "curr2adjsensor"])
        output_names.append("curr_stereo_feat")

    if arch == "panoptic":
        output_names.extend(["inst_center", "inst_offset"])

    out_onnx = Path(args.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            tuple(inputs),
            str(out_onnx),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
        )
    print(f"Exported ONNX to {out_onnx} (inputs={input_names}, outputs={output_names})")

    if args.fuse_occhead and task in ("occ", "det+occ") and arch not in ("bevdet3d", "bevdet3d-4d-stereo"):
        from fuse_occhead_onnx import fuse_occhead
        fused_path = str(out_onnx.with_name(out_onnx.stem + "_fused_occhead.onnx"))
        fuse_occhead(str(out_onnx), fused_path)

    if args.out_cfg:
        write_yaml_config(cfg, task, arch, Path(args.out_cfg))


if __name__ == "__main__":
    main()
