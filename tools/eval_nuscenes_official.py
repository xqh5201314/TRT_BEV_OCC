#!/usr/bin/env python3
"""Official nuScenes Detection Benchmark (NuScenesEval) + Multi-Frame FlashOCC LiDAR/GT Evaluator.

Runs 100% official `nuscenes.eval.detection.evaluate.NuScenesEval` (detection_cvpr_2019)
on TRT_BEV_OCC dataset predictions (`bevdet_egoboxes_*.txt`), using exact BEVDet/MMDet3D
box-to-global conversion and speed-based attribute assignment.

Also evaluates multi-frame FlashOCC binary outputs (`occ_label_*.bin`) against real LiDAR
point clouds (`samples/LIDAR_TOP/*.pcd.bin`) and nuScenes GT 3D boxes across the entire split.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.evaluate import NuScenesEval
from nuscenes.utils.data_classes import Box as NuScenesBox

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

DEFAULT_ATTRIBUTE = {
    "car": "vehicle.parked",
    "pedestrian": "pedestrian.moving",
    "trailer": "vehicle.parked",
    "truck": "vehicle.parked",
    "bus": "vehicle.moving",
    "motorcycle": "cycle.without_rider",
    "construction_vehicle": "vehicle.parked",
    "bicycle": "cycle.without_rider",
    "barrier": "",
    "traffic_cone": "",
}

DET_TO_OCC = {
    0: 4, 1: 10, 2: 5, 3: 3, 4: 9,
    5: 1, 6: 6, 7: 2, 8: 7, 9: 8,
}


def load_ego_boxes_txt(txt_path: Path):
    boxes = []
    if not txt_path.exists():
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            p = [float(v) for v in line.strip().split()]
            if len(p) < 9:
                continue
            if len(p) >= 12:
                x, y, z_bot, l, w, h, yaw, vx, vy, score, lbl, tid = p[:12]
                tid = int(round(tid))
            elif len(p) >= 11:
                x, y, z_bot, l, w, h, yaw, vx, vy, score, lbl = p[:11]
                tid = -1
            else:
                x, y, z_bot, l, w, h, yaw, score, lbl = p[:9]
                vx, vy = 0.0, 0.0
                tid = -1
            boxes.append((x, y, z_bot, l, w, h, yaw, vx, vy, score, int(round(lbl)), tid))
    return boxes


def eval_det3d_official(pred_dir: str, info_dir: str, dataroot: str, version: str,
                        eval_set: str, name: str, nusc: NuScenes):
    meta = json.load(open(Path(info_dir) / "eval_meta.json", "r", encoding="utf-8"))
    pred_path = Path(pred_dir)

    results = {}
    total_boxes = 0
    for item in meta:
        idx = item["idx"]
        stok = item["sample_token"]
        trans = np.array(item["ego2global_translation"], dtype=np.float64)
        rot = Quaternion(item["ego2global_rotation"])

        raw_boxes = load_ego_boxes_txt(pred_path / f"bevdet_egoboxes_{idx}.txt")
        annos = []
        for x, y, z_bot, l, w, h, yaw, vx, vy, score, lbl, _tid in raw_boxes:
            if not (0 <= lbl < len(CLASSES)):
                continue
            cname = CLASSES[lbl]
            # PostprocessGPU outputs bottom-center z; NuScenesBox expects box geometric center z
            center = np.array([x, y, z_bot + 0.5 * h], dtype=np.float64)
            wlh = np.array([w, l, h], dtype=np.float64)
            quat = Quaternion(axis=[0, 0, 1], radians=yaw)
            vel = np.array([vx, vy, 0.0], dtype=np.float64)

            nbox = NuScenesBox(center, wlh, quat, velocity=vel)
            nbox.rotate(rot)
            nbox.translate(trans)

            speed = math.hypot(nbox.velocity[0], nbox.velocity[1])
            if speed > 0.2:
                if cname in ("car", "construction_vehicle", "bus", "truck", "trailer"):
                    attr = "vehicle.moving"
                elif cname in ("bicycle", "motorcycle"):
                    attr = "cycle.with_rider"
                else:
                    attr = DEFAULT_ATTRIBUTE[cname]
            else:
                if cname == "pedestrian":
                    attr = "pedestrian.standing"
                elif cname == "bus":
                    attr = "vehicle.stopped"
                else:
                    attr = DEFAULT_ATTRIBUTE[cname]

            annos.append({
                "sample_token": stok,
                "translation": nbox.center.tolist(),
                "size": nbox.wlh.tolist(),
                "rotation": nbox.orientation.elements.tolist(),
                "velocity": nbox.velocity[:2].tolist(),
                "detection_name": cname,
                "detection_score": float(score),
                "attribute_name": attr,
            })
        total_boxes += len(annos)
        results[stok] = annos

    submission = {
        "meta": {
            "use_camera": True,
            "use_lidar": False,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    eval_out = pred_path / "nusc_eval"
    eval_out.mkdir(parents=True, exist_ok=True)
    res_json = eval_out / "results_nusc.json"
    with open(res_json, "w", encoding="utf-8") as f:
        json.dump(submission, f)

    cfg = config_factory("detection_cvpr_2019")
    nusc_eval = NuScenesEval(
        nusc,
        config=cfg,
        result_path=str(res_json),
        eval_set=eval_set,
        output_dir=str(eval_out),
        verbose=False,
    )
    metrics_summary = nusc_eval.main(render_curves=False)

    print(f"\n==================== OFFICIAL NuScenesEval ({version}/{eval_set}): {name} ====================")
    print(f"Frames: {len(meta)} | Total predicted boxes: {total_boxes} ({total_boxes / max(1, len(meta)):.1f}/frame)")
    print(f"  mAP  : {metrics_summary['mean_ap']:.4f}")
    print(f"  NDS  : {metrics_summary['nd_score']:.4f}")
    tp = metrics_summary["tp_errors"]
    print(f"  mATE : {tp['trans_err']:.4f} m")
    print(f"  mASE : {tp['scale_err']:.4f}")
    print(f"  mAOE : {tp['orient_err']:.4f} rad ({math.degrees(tp['orient_err']):.1f} deg)")
    print(f"  mAVE : {tp['vel_err']:.4f} m/s")
    print(f"  mAAE : {tp['attr_err']:.4f}")
    print("  Per-class AP (mean over {0.5, 1.0, 2.0, 4.0}m) & TP errors:")
    for cname in CLASSES:
        ap = metrics_summary["mean_dist_aps"].get(cname, float("nan"))
        if math.isnan(ap):
            continue
        ce = metrics_summary["label_tp_errors"][cname]
        print(f"    {cname:22s}: AP={ap:.4f} | ATE={ce['trans_err']:.3f}m | ASE={ce['scale_err']:.3f} | "
              f"AOE={ce['orient_err']:.3f} | AVE={ce['vel_err']:.3f} | AAE={ce['attr_err']:.3f}")
    return metrics_summary


def eval_occ_multiframe(occ_dir: str, info_dir: str, name: str):
    meta = json.load(open(Path(info_dir) / "eval_meta.json", "r", encoding="utf-8"))
    occ_path = Path(occ_dir)
    samples_dir = Path(info_dir) / "samples_info"

    tot_vox = 0
    tot_exact = 0
    tot_near = 0
    tot_ag_vox = 0
    tot_ag_exact = 0
    tot_ag_near = 0
    tot_gt_boxes = 0
    tot_gt_geo = 0
    tot_gt_sem = 0
    frames_ok = 0

    for item in meta:
        idx = item["idx"]
        bin_p = occ_path / f"occ_label_{idx}.bin"
        if not bin_p.exists():
            continue
        occ = np.fromfile(bin_p, dtype=np.uint8).reshape(200, 200, 16)
        non_free = (occ != 17)

        pts = np.fromfile(item["lidar_path"], dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
        R = Quaternion(item["lidar2ego_rotation"]).rotation_matrix
        T = np.array(item["lidar2ego_translation"], dtype=np.float64)
        pts_ego = (pts @ R.T) + T[None, :]

        x, y, z = pts_ego[:, 0], pts_ego[:, 1], pts_ego[:, 2]
        r_xy = np.hypot(x, y)
        m = (r_xy >= 2.5) & (x >= -40.0) & (x < 40.0) & (y >= -40.0) & (y < 40.0) & (z >= -1.0) & (z < 5.4)
        gx = np.floor((x[m] + 40.0) / 0.4).astype(np.int32)
        gy = np.floor((y[m] + 40.0) / 0.4).astype(np.int32)
        gz = np.floor((z[m] + 1.0) / 0.4).astype(np.int32)
        u_lin = np.unique(gx * (200 * 16) + gy * 16 + gz)
        ux = u_lin // (200 * 16)
        uy = (u_lin // 16) % 200
        uz = u_lin % 16

        pad = np.pad(non_free, 1, mode="constant", constant_values=False)
        dilated = np.zeros_like(non_free)
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    dilated |= pad[dx:dx + 200, dy:dy + 200, dz:dz + 16]

        tot_vox += len(u_lin)
        tot_exact += int(non_free[ux, uy, uz].sum())
        tot_near += int(dilated[ux, uy, uz].sum())

        ag = uz >= 4
        tot_ag_vox += int(ag.sum())
        tot_ag_exact += int(non_free[ux[ag], uy[ag], uz[ag]].sum())
        tot_ag_near += int(dilated[ux[ag], uy[ag], uz[ag]].sum())

        sy = yaml.safe_load(open(samples_dir / f"sample{idx:04d}.yaml", "r", encoding="utf-8"))
        ann_boxes, ann_labels = sy["ann_infos"]
        ann_pts = sy["num_lidar_pts"]
        for b, lbl, npts in zip(ann_boxes, ann_labels, ann_pts):
            if npts < 5 or abs(b[0]) >= 39.0 or abs(b[1]) >= 39.0:
                continue
            target_occ = DET_TO_OCC.get(lbl, -1)
            r_max = 0.5 * math.hypot(b[3], b[4]) + 0.4
            ix0 = max(0, int(math.floor((b[0] - r_max + 40.0) / 0.4)))
            ix1 = min(200, int(math.ceil((b[0] + r_max + 40.0) / 0.4)))
            iy0 = max(0, int(math.floor((b[1] - r_max + 40.0) / 0.4)))
            iy1 = min(200, int(math.ceil((b[1] + r_max + 40.0) / 0.4)))
            z_bot = b[2] - 0.5 * b[5]
            iz0 = max(0, int(math.floor((z_bot + 1.0) / 0.4)))
            iz1 = min(16, int(math.ceil((z_bot + b[5] + 1.0) / 0.4)))
            sub = occ[ix0:ix1, iy0:iy1, iz0:iz1]
            if sub.size == 0:
                continue
            tot_gt_boxes += 1
            if np.any(sub != 17):
                tot_gt_geo += 1
            if np.any(sub == target_occ):
                tot_gt_sem += 1
        frames_ok += 1

    print(f"  {name:34s} ({frames_ok:3d}f) | LiDAR Exact={tot_exact/max(1,tot_vox)*100:5.1f}% "
          f"(±1vox={tot_near/max(1,tot_vox)*100:5.1f}%) | "
          f"Above-gnd={tot_ag_exact/max(1,tot_ag_vox)*100:5.1f}% (±1vox={tot_ag_near/max(1,tot_ag_vox)*100:5.1f}%) | "
          f"GT Box(pts>=5) Geo={tot_gt_geo}/{tot_gt_boxes} ({tot_gt_geo/max(1,tot_gt_boxes)*100:5.1f}%) "
          f"Sem={tot_gt_sem}/{tot_gt_boxes} ({tot_gt_sem/max(1,tot_gt_boxes)*100:5.1f}%)")


def eval_track3d_official(pred_dir: str, info_dir: str, dataroot: str, version: str,
                          eval_set: str, name: str, track_thresh: float = 0.2):
    from nuscenes.eval.common.config import config_factory as track_config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval

    TRACKING_CLASSES = {
        "bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck",
    }
    meta = json.load(open(Path(info_dir) / "eval_meta.json", "r", encoding="utf-8"))
    pred_path = Path(pred_dir)

    results = {}
    total_boxes = 0
    for item in meta:
        idx = item["idx"]
        stok = item["sample_token"]
        trans = np.array(item["ego2global_translation"], dtype=np.float64)
        rot = Quaternion(item["ego2global_rotation"])

        raw_boxes = load_ego_boxes_txt(pred_path / f"bevdet_egoboxes_{idx}.txt")
        annos = []
        for x, y, z_bot, l, w, h, yaw, vx, vy, score, lbl, tid in raw_boxes:
            if not (0 <= lbl < len(CLASSES)):
                continue
            cname = CLASSES[lbl]
            if cname not in TRACKING_CLASSES:
                continue
            if score < track_thresh or tid < 0:
                continue
            center = np.array([x, y, z_bot + 0.5 * h], dtype=np.float64)
            wlh = np.array([w, l, h], dtype=np.float64)
            quat = Quaternion(axis=[0, 0, 1], radians=yaw)
            vel = np.array([vx, vy, 0.0], dtype=np.float64)

            nbox = NuScenesBox(center, wlh, quat, velocity=vel)
            nbox.rotate(rot)
            nbox.translate(trans)

            annos.append({
                "sample_token": stok,
                "translation": nbox.center.tolist(),
                "size": nbox.wlh.tolist(),
                "rotation": nbox.orientation.elements.tolist(),
                "velocity": nbox.velocity[:2].tolist(),
                "tracking_id": str(tid),
                "tracking_name": cname,
                "tracking_score": float(score),
            })
        total_boxes += len(annos)
        results[stok] = annos

    submission = {
        "meta": {
            "use_camera": True,
            "use_lidar": False,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    eval_out = pred_path / "nusc_track_eval"
    eval_out.mkdir(parents=True, exist_ok=True)
    res_json = eval_out / "results_nusc_tracking.json"
    with open(res_json, "w", encoding="utf-8") as f:
        json.dump(submission, f)

    cfg = track_config_factory("tracking_nips_2019")
    track_eval = TrackingEval(
        config=cfg,
        result_path=str(res_json),
        eval_set=eval_set,
        output_dir=str(eval_out),
        verbose=False,
        nusc_version=version,
        nusc_dataroot=dataroot,
    )
    metrics_summary = track_eval.main(render_curves=False)
    print(f"\n==================== OFFICIAL TrackingEval ({version}/{eval_set}): {name} ====================")
    print(f"Frames: {len(meta)} | Total tracked boxes (score>={track_thresh:.2f}): {total_boxes}")
    print(f"  AMOTA : {metrics_summary['amota']:.4f}")
    print(f"  AMOTP : {metrics_summary['amotp']:.4f} m")
    print(f"  RECALL: {metrics_summary['recall']:.4f}")
    print(f"  MOTA  : {metrics_summary['mota']:.4f}")
    print(f"  IDS   : {metrics_summary['ids']} | FRAG: {metrics_summary['frag']} | TP: {metrics_summary['tp']} | FP: {metrics_summary['fp']} | FN: {metrics_summary['fn']}")
    return metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Official NuScenesEval + TrackingEval + Multi-Frame FlashOCC Evaluator")
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--eval-set", default="mini_val")
    parser.add_argument("--info-dir", required=True)
    parser.add_argument("--det", action="append", default=[], help="NAME:PRED_DIR pairs for Det3D evaluation")
    parser.add_argument("--track", action="append", default=[], help="NAME:PRED_DIR pairs for Sparse4D 3D MOT TrackingEval")
    parser.add_argument("--track-thresh", type=float, default=0.2, help="Score threshold for TrackingEval")
    parser.add_argument("--occ", action="append", default=[], help="NAME:OCC_DIR pairs for FlashOCC evaluation")
    args = parser.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    for spec in args.det:
        name, pdir = spec.split(":", 1)
        eval_det3d_official(pdir, args.info_dir, args.dataroot, args.version, args.eval_set, name, nusc)

    for spec in args.track:
        name, pdir = spec.split(":", 1)
        eval_track3d_official(pdir, args.info_dir, args.dataroot, args.version, args.eval_set, name, args.track_thresh)

    if args.occ:
        print(f"\n==================== Multi-Frame FlashOCC vs LiDAR & GT 3D Boxes ({args.eval_set}) ====================")
        for spec in args.occ:
            name, odir = spec.split(":", 1)
            eval_occ_multiframe(odir, args.info_dir, name)


if __name__ == "__main__":
    main()
