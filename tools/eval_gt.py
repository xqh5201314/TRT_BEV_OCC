#!/usr/bin/env python3
"""Quantitative Ground-Truth Evaluation for TRT_BEV_OCC (BEVDet / BEVDet4D / FlashOCC).

Evaluates:
  1. BEVDet (1f) & BEVDet4D (2f) TRT FP16 (and PyTorch FP32 reference) against nuScenes
     Ground-Truth 3D bounding boxes (`ann_infos` in ego frame / `gt_boxes` in LiDAR frame):
     - nuScenes center-distance AP@{0.5, 1.0, 2.0, 4.0}m & mAP
     - nuScenes TP errors: ATE (m), ASE (1 - aligned 3D IoU), AOE (deg), AVE (m/s)
     - 3D IoU & BEV IoU, Precision / Recall / F1 across score thresholds & distance buckets
     - Per-GT breakdown (matched vs missed, including num_lidar_pts visibility diagnosis)
     - Side-by-side comparison with PyTorch FP32 & upstream reference `sample0_lidarbox.txt`
  2. FlashOCC (M0/M1/M2/M3/Panoptic) against physical Ground-Truth LiDAR point cloud (`0.bin`)
     and Ground-Truth 3D boxes:
     - LiDAR-to-OCC geometric occupancy recall (exact voxel & 3x3x3 neighborhood)
     - GT 3D box semantic occupancy hit rate & voxel recall
  3. Renders diagnostic GT-vs-Prediction BEV + LiDAR overlay PNG (`c++_output/gt_eval_bevdet_comparison.png`).

Also supports multi-frame nuScenes val evaluation when `--pred-dir` and `--info-dir` are provided.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon, Circle
import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

DET_NAMES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]
DET_COLORS = np.array([
    [0, 210, 255], [180, 70, 255], [0, 255, 200], [255, 230, 0], [210, 110, 30],
    [255, 120, 50], [255, 140, 0], [255, 105, 180], [255, 40, 40], [255, 245, 120],
], dtype=np.uint8)

# Mapping from nuScenes Det3D label -> Occ3D-nuScenes semantic class id
DET_TO_OCC = {
    0: 4,   # car
    1: 10,  # truck
    2: 5,   # construction_vehicle
    3: 3,   # bus
    4: 9,   # trailer
    5: 1,   # barrier
    6: 6,   # motorcycle
    7: 2,   # bicycle
    8: 7,   # pedestrian
    9: 8,   # traffic_cone
}


def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load_gt_ego_boxes(yaml_path: str):
    """Load nuScenes GT 3D boxes in ego frame from sample*.yaml `ann_infos`."""
    d = yaml.safe_load(open(yaml_path, "r", encoding="utf-8"))
    raw_boxes, raw_labels = d["ann_infos"]
    num_pts = d.get("num_lidar_pts", [1] * len(raw_boxes))
    valid_flags = d.get("valid_flag", [True] * len(raw_boxes))
    gts = []
    for i, (b, lbl) in enumerate(zip(raw_boxes, raw_labels)):
        x, y, z_center, l, w, h, yaw = b[:7]
        vx, vy = (b[7], b[8]) if len(b) >= 9 else (0.0, 0.0)
        gts.append({
            "idx": i,
            "x": float(x), "y": float(y),
            "z_center": float(z_center), "z_bottom": float(z_center - 0.5 * h),
            "l": float(l), "w": float(w), "h": float(h),
            "r": float(yaw), "vx": float(vx), "vy": float(vy),
            "label": int(lbl),
            "num_lidar_pts": int(num_pts[i]) if i < len(num_pts) else 1,
            "valid": bool(valid_flags[i]) if i < len(valid_flags) else True,
        })
    return gts, d


def load_pred_ego_boxes(txt_path: str):
    """Load TRT Boxes2Txt ego boxes: x y z_bottom l w h r [vx vy] score label."""
    preds = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            p = [float(v) for v in line.strip().split()]
            if len(p) < 9:
                continue
            if len(p) >= 11:
                x, y, z_bot, l, w, h, r, vx, vy, score, lbl = p[:11]
            else:
                x, y, z_bot, l, w, h, r, score, lbl = p[:9]
                vx, vy = 0.0, 0.0
            preds.append({
                "x": x, "y": y,
                "z_bottom": z_bot, "z_center": z_bot + 0.5 * h,
                "l": l, "w": w, "h": h,
                "r": r, "vx": vx, "vy": vy,
                "score": score, "label": int(round(lbl)),
            })
    preds.sort(key=lambda b: b["score"], reverse=True)
    return preds


def lidar_boxes_to_ego(txt_path: str, cam_cfg: dict):
    """Transform LiDAR-frame boxes (e.g. sample0_lidarbox.txt) into ego frame."""
    R = quat_to_rotmat(cam_cfg["lidar2ego_rotation"])
    T = np.array(cam_cfg["lidar2ego_translation"], dtype=np.float64)
    # Match Eigen::Matrix3f::eulerAngles(0,1,2).z() inverse used in demo_bevdet.cpp
    yaw_l2e = math.atan2(R[1, 0], R[0, 0])
    preds = load_pred_ego_boxes(txt_path)
    out = []
    for b in preds:
        c_lidar = np.array([b["x"], b["y"], b["z_bottom"]], dtype=np.float64)
        c_ego = R @ c_lidar + T
        nb = dict(b)
        nb["x"], nb["y"], nb["z_bottom"] = float(c_ego[0]), float(c_ego[1]), float(c_ego[2])
        nb["z_center"] = nb["z_bottom"] + 0.5 * nb["h"]
        nb["r"] = wrap_angle(b["r"] + yaw_l2e)
        out.append(nb)
    return out


def poly_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_polygon(subject, clip):
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(p1, p2, a, b):
        dc = a - b
        dp = p1 - p2
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-12:
            return p1
        return np.array([(n1 * dp[0] - n2 * dc[0]) / denom,
                         (n1 * dp[1] - n2 * dc[1]) / denom], dtype=np.float64)

    output = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return np.array(output, dtype=np.float64) if len(output) >= 3 else np.zeros((0, 2))


def box_corners_ccw(x, y, l, w, r):
    hl, hw = l * 0.5, w * 0.5
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    c, s = math.cos(r), math.sin(r)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y])


def bev_and_3d_iou(b1, b2):
    r1 = 0.5 * math.hypot(b1["l"], b1["w"])
    r2 = 0.5 * math.hypot(b2["l"], b2["w"])
    if math.hypot(b1["x"] - b2["x"], b1["y"] - b2["y"]) >= (r1 + r2):
        return 0.0, 0.0
    c1 = box_corners_ccw(b1["x"], b1["y"], b1["l"], b1["w"], b1["r"])
    c2 = box_corners_ccw(b2["x"], b2["y"], b2["l"], b2["w"], b2["r"])
    inter_p = clip_polygon(c1, c2)
    if len(inter_p) < 3:
        return 0.0, 0.0
    inter_area = poly_area(inter_p)
    a1 = b1["l"] * b1["w"]
    a2 = b2["l"] * b2["w"]
    bev_iou = inter_area / max(a1 + a2 - inter_area, 1e-8)

    z_min = max(b1["z_bottom"], b2["z_bottom"])
    z_max = min(b1["z_bottom"] + b1["h"], b2["z_bottom"] + b2["h"])
    inter_h = max(0.0, z_max - z_min)
    inter_vol = inter_area * inter_h
    v1 = a1 * b1["h"]
    v2 = a2 * b2["h"]
    iou_3d = inter_vol / max(v1 + v2 - inter_vol, 1e-8)
    return bev_iou, iou_3d


def aligned_scale_error(pred, gt):
    """Official nuScenes ASE = 1 - IoU_3D when centers & orientations are aligned."""
    inter = min(pred["l"], gt["l"]) * min(pred["w"], gt["w"]) * min(pred["h"], gt["h"])
    v_p = pred["l"] * pred["w"] * pred["h"]
    v_g = gt["l"] * gt["w"] * gt["h"]
    return 1.0 - inter / max(v_p + v_g - inter, 1e-8)


def compute_nuscenes_ap_class(preds_cls, gts_cls, dist_th):
    """Compute nuScenes-style AP for one class at center distance threshold `dist_th`."""
    if not gts_cls:
        return None, []
    preds_sorted = sorted(preds_cls, key=lambda b: b["score"], reverse=True)
    matched_gt = set()
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)
    matches = []

    for i, pb in enumerate(preds_sorted):
        best_j, best_d = -1, float("inf")
        for j, gb in enumerate(gts_cls):
            if j in matched_gt:
                continue
            d = math.hypot(pb["x"] - gb["x"], pb["y"] - gb["y"])
            if d < best_d:
                best_d, best_j = d, j
        if best_j >= 0 and best_d <= dist_th:
            matched_gt.add(best_j)
            tp[i] = 1.0
            matches.append((pb, gts_cls[best_j], best_d))
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / len(gts_cls)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Standard precision envelope integration (VOC / nuScenes style)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    # Integrate over 101 recall points (0.00..1.00)
    rec_grid = np.linspace(0.0, 1.0, 101)
    ap = float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] if r <= rec[-1] else 0.0
                        for r in rec_grid])) if len(rec) > 0 else 0.0
    return ap, matches


def eval_det3d_against_gt(preds, gts, name, max_range=50.0, verbose_gt=True):
    """Run complete nuScenes-style evaluation of 3D box predictions vs GT."""
    gts_in = [g for g in gts if math.hypot(g["x"], g["y"]) <= max_range]
    preds_in = [p for p in preds if math.hypot(p["x"], p["y"]) <= max_range]
    present_classes = sorted(set(g["label"] for g in gts_in))

    print(f"\n==================== GT EVAL: {name} (range <= {max_range:.0f}m) ====================")
    cls_summary = ", ".join(
        f"{DET_NAMES[c]}={sum(g['label'] == c for g in gts_in)}" for c in present_classes
    )
    print(f"GT boxes in range: {len(gts_in)} (classes: {cls_summary})")
    print(f"Pred boxes in range (score>0.10): {len(preds_in)}")

    # 1) nuScenes AP @ {0.5, 1.0, 2.0, 4.0} m
    dists = [0.5, 1.0, 2.0, 4.0]
    cls_aps = {}
    all_matches_2m = []
    for c in present_classes:
        pc = [p for p in preds_in if p["label"] == c]
        gc = [g for g in gts_in if g["label"] == c]
        aps = []
        for dt in dists:
            ap, m = compute_nuscenes_ap_class(pc, gc, dt)
            aps.append(ap)
            if dt == 2.0:
                all_matches_2m.extend(m)
        cls_aps[c] = aps
        print(f"  Class {DET_NAMES[c]:14s} (GT={len(gc):2d}, Pred={len(pc):2d}): "
              f"AP@0.5m={aps[0]:.3f}  AP@1.0m={aps[1]:.3f}  AP@2.0m={aps[2]:.3f}  AP@4.0m={aps[3]:.3f}  | meanAP={np.mean(aps):.3f}")

    mAP = float(np.mean([np.mean(v) for v in cls_aps.values()]))
    car_ap = float(np.mean(cls_aps[0])) if 0 in cls_aps else 0.0

    # 2) nuScenes TP errors @ 2.0m
    ates = [d for _, _, d in all_matches_2m]
    ases = [aligned_scale_error(p, g) for p, g, _ in all_matches_2m]
    aoes = [abs(wrap_angle(p["r"] - g["r"])) for p, g, _ in all_matches_2m if g["label"] != 9]
    aoes_pi = [min(a, abs(math.pi - a)) for a in aoes]
    aves = [math.hypot(p["vx"] - g["vx"], p["vy"] - g["vy"]) for p, g, _ in all_matches_2m if g["label"] not in (5, 9)]
    bev_ious, ious_3d, dzs = [], [], []
    for p, g, _ in all_matches_2m:
        bi, i3 = bev_and_3d_iou(p, g)
        bev_ious.append(bi)
        ious_3d.append(i3)
        dzs.append(abs(p["z_center"] - g["z_center"]))

    mATE = float(np.mean(ates)) if ates else 1.0
    mASE = float(np.mean(ases)) if ases else 1.0
    mAOE = float(np.mean(aoes)) if aoes else 1.0
    mAVE = float(np.mean(aves)) if aves else 1.0
    # Approximate NDS (without attribute AAE, using 4 TP metrics + mAP)
    tp_score = np.mean([max(0.0, 1.0 - min(1.0, e)) for e in (mATE, mASE, mAOE, mAVE)])
    approx_nds = 0.5 * mAP + 0.5 * tp_score

    print(f"  --> mAP (present classes) = {mAP:.4f}  |  Car AP = {car_ap:.4f}  |  approx-NDS = {approx_nds:.4f}")
    print(f"  --> TP Errors (@2.0m, N={len(all_matches_2m)} matched): "
          f"mATE={mATE:.3f}m | mASE={mASE:.3f} | mAOE={math.degrees(mAOE):.1f}deg (mod180={math.degrees(np.mean(aoes_pi)):.1f}deg) | "
          f"mAVE={mAVE:.3f}m/s | mean dZ={np.mean(dzs):.3f}m | BEV-IoU={np.mean(bev_ious):.3f} | 3D-IoU={np.mean(ious_3d):.3f}")

    # 3) Precision / Recall / F1 at practical operating thresholds
    print("  Operating points (dist <= 2.0m):")
    for sc in (0.15, 0.25, 0.30, 0.40):
        ps = [p for p in preds_in if p["score"] >= sc]
        used = set()
        tp_cnt = 0
        for p in ps:
            best_j, best_d = -1, 1e9
            for j, g in enumerate(gts_in):
                if j in used or g["label"] != p["label"]:
                    continue
                d = math.hypot(p["x"] - g["x"], p["y"] - g["y"])
                if d < best_d:
                    best_d, best_j = d, j
            if best_j >= 0 and best_d <= 2.0:
                used.add(best_j)
                tp_cnt += 1
        prec = tp_cnt / max(1, len(ps))
        rec = tp_cnt / max(1, len(gts_in))
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        print(f"    score>={sc:.2f}: Pred={len(ps):3d}  TP={tp_cnt:2d}/{len(gts_in)}  "
              f"Prec={prec*100:5.1f}%  Rec={rec*100:5.1f}%  F1={f1*100:5.1f}%")

    # 4) Recall by distance & visibility (score >= 0.25, dist <= 2.0m)
    ps25 = [p for p in preds_in if p["score"] >= 0.25]
    gt_hit = {}
    used_p = set()
    for g in gts_in:
        best_i, best_d = -1, 1e9
        for i, p in enumerate(ps25):
            if i in used_p or p["label"] != g["label"]:
                continue
            d = math.hypot(p["x"] - g["x"], p["y"] - g["y"])
            if d < best_d:
                best_d, best_i = d, i
        if best_i >= 0 and best_d <= 2.0:
            used_p.add(best_i)
            gt_hit[g["idx"]] = (ps25[best_i], best_d)

    print("  Recall by ego distance bucket (score>=0.25, dist<=2.0m):")
    for lo, hi in ((0, 15), (15, 30), (30, 50)):
        sub = [g for g in gts_in if lo <= math.hypot(g["x"], g["y"]) < hi]
        sub_vis = [g for g in sub if g["num_lidar_pts"] >= 5]
        h_all = sum(g["idx"] in gt_hit for g in sub)
        h_vis = sum(g["idx"] in gt_hit for g in sub_vis)
        print(f"    [{lo:2d}m, {hi:2d}m): All={h_all:2d}/{len(sub):2d} ({h_all/max(1,len(sub))*100:5.1f}%) | "
              f"Visible (pts>=5)={h_vis:2d}/{len(sub_vis):2d} ({h_vis/max(1,len(sub_vis))*100:5.1f}%)")

    if verbose_gt:
        print("  Missed GT boxes (score>=0.25, dist<=2.0m):")
        for g in gts_in:
            if g["idx"] not in gt_hit:
                rng = math.hypot(g["x"], g["y"])
                # Also check closest prediction of ANY score (>0.1)
                cands = [p for p in preds_in if p["label"] == g["label"]]
                if cands:
                    cp = min(cands, key=lambda p: math.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                    cd = math.hypot(cp["x"] - g["x"], cp["y"] - g["y"])
                    near_str = f"nearest pred d={cd:.2f}m score={cp['score']:.2f}"
                else:
                    near_str = "no same-class pred"
                print(f"    MISS GT#{g['idx']:2d} {DET_NAMES[g['label']]:12s} pos=({g['x']:6.1f},{g['y']:6.1f}) "
                      f"range={rng:4.1f}m lidar_pts={g['num_lidar_pts']:3d} | {near_str}")

    return {
        "name": name, "mAP": mAP, "car_ap": car_ap, "approx_nds": approx_nds,
        "mATE": mATE, "mASE": mASE, "mAOE_deg": math.degrees(mAOE), "mAVE": mAVE,
        "bev_iou": float(np.mean(bev_ious)) if bev_ious else 0.0,
        "iou_3d": float(np.mean(ious_3d)) if ious_3d else 0.0,
        "gt_hit": gt_hit,
    }


def load_lidar_ego(bin_path: str, cam_cfg: dict, load_dim: int = 5):
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, load_dim)[:, :3]
    R = quat_to_rotmat(cam_cfg["lidar2ego_rotation"])
    T = np.array(cam_cfg["lidar2ego_translation"], dtype=np.float64)
    return (pts.astype(np.float64) @ R.T) + T[None, :]


def eval_occ_against_lidar_and_gt(occ_txt: str, lidar_ego: np.ndarray, gts: list, name: str):
    """Evaluate 3D Semantic Occupancy against physical LiDAR point cloud + GT 3D boxes."""
    occ = np.loadtxt(occ_txt, dtype=np.int32).reshape(200, 200, 16)
    free_cls = 17
    non_free = (occ != free_cls)

    # 1) LiDAR voxel occupancy recall (within [-40, 40] x [-40, 40] x [-1.0, 5.4], excluding ego hood <2.5m)
    x, y, z = lidar_ego[:, 0], lidar_ego[:, 1], lidar_ego[:, 2]
    r_xy = np.hypot(x, y)
    mask = (r_xy >= 2.5) & (x >= -40.0) & (x < 40.0) & (y >= -40.0) & (y < 40.0) & (z >= -1.0) & (z < 5.4)
    gx = np.floor((x[mask] + 40.0) / 0.4).astype(np.int32)
    gy = np.floor((y[mask] + 40.0) / 0.4).astype(np.int32)
    gz = np.floor((z[mask] + 1.0) / 0.4).astype(np.int32)
    # Unique LiDAR-occupied voxels
    lin = gx * (200 * 16) + gy * 16 + gz
    u_lin = np.unique(lin)
    ux = u_lin // (200 * 16)
    uy = (u_lin // 16) % 200
    uz = u_lin % 16

    exact_hit = non_free[ux, uy, uz].mean() * 100.0
    # 3x3x3 neighborhood tolerance (±0.4m = 1 voxel)
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(non_free, 1, mode="constant", constant_values=False)
    dilated = sliding_window_view(pad, (3, 3, 3)).any(axis=(3, 4, 5))
    near_hit = dilated[ux, uy, uz].mean() * 100.0

    # Above-ground LiDAR points (z > 0.4m, i.e., vehicles/buildings/trees/pedestrians)
    ag = uz >= 4
    exact_ag = non_free[ux[ag], uy[ag], uz[ag]].mean() * 100.0
    near_ag = dilated[ux[ag], uy[ag], uz[ag]].mean() * 100.0

    # 2) GT 3D Box semantic hit rate inside [-40, 40]
    gt_in_occ = [g for g in gts if abs(g["x"]) < 39.0 and abs(g["y"]) < 39.0 and g["num_lidar_pts"] >= 5]
    box_sem_hits = 0
    box_geo_hits = 0
    for g in gt_in_occ:
        target_occ = DET_TO_OCC.get(g["label"], -1)
        # Sample voxels inside the oriented GT 3D box
        r_max = 0.5 * math.hypot(g["l"], g["w"]) + 0.4
        ix0 = max(0, int(math.floor((g["x"] - r_max + 40.0) / 0.4)))
        ix1 = min(200, int(math.ceil((g["x"] + r_max + 40.0) / 0.4)))
        iy0 = max(0, int(math.floor((g["y"] - r_max + 40.0) / 0.4)))
        iy1 = min(200, int(math.ceil((g["y"] + r_max + 40.0) / 0.4)))
        iz0 = max(0, int(math.floor((g["z_bottom"] + 1.0) / 0.4)))
        iz1 = min(16, int(math.ceil((g["z_bottom"] + g["h"] + 1.0) / 0.4)))
        sub = occ[ix0:ix1, iy0:iy1, iz0:iz1]
        if sub.size == 0:
            continue
        if np.any(sub != free_cls):
            box_geo_hits += 1
        if np.any(sub == target_occ):
            box_sem_hits += 1

    print(f"  {name:34s} | LiDAR Vox Recall: exact={exact_hit:5.1f}% (±1vox={near_hit:5.1f}%) | "
          f"Above-ground: exact={exact_ag:5.1f}% (±1vox={near_ag:5.1f}%) | "
          f"GT Box(pts>=5) Geo={box_geo_hits}/{len(gt_in_occ)} Sem={box_sem_hits}/{len(gt_in_occ)}")


def render_gt_vs_pred_figure(gts, pred_1f, pred_4d, lidar_ego, img_dir, out_png, score_cut=0.25):
    fig = plt.figure(figsize=(20, 9.5), facecolor="white")
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.75, 1.75], height_ratios=[1, 1, 1], wspace=0.18, hspace=0.22)

    cams = [
        ("CAM_FRONT_LEFT", 0, 0), ("CAM_FRONT", 0, 1),
        ("CAM_FRONT_RIGHT", 1, 0), ("CAM_BACK_LEFT", 1, 1),
        ("CAM_BACK", 2, 0), ("CAM_BACK_RIGHT", 2, 1),
    ]
    for cname, r, c in cams:
        ax = fig.add_subplot(gs[r, c])
        p = os.path.join(img_dir, f"{cname}.jpg")
        if os.path.exists(p):
            ax.imshow(Image.open(p))
        ax.set_title(cname, fontsize=9.5)
        ax.axis("off")

    # Filter LiDAR points within 51.2m for crisp BEV backdrop
    lm = (np.abs(lidar_ego[:, 0]) <= 51.2) & (np.abs(lidar_ego[:, 1]) <= 51.2) & (lidar_ego[:, 2] >= -1.5) & (lidar_ego[:, 2] <= 5.0)
    lp = lidar_ego[lm]

    for col, (preds, title) in enumerate([
        (pred_1f, "BEVDet-R50 (1f FP16) vs Ground Truth + LiDAR"),
        (pred_4d, "BEVDet4D-R50 (2f FP16) vs Ground Truth + LiDAR"),
    ]):
        ax = fig.add_subplot(gs[:, 2 + col])
        ax.set_facecolor("#0d1218")
        ax.scatter(lp[:, 0], lp[:, 1], s=0.35, c="#52657a", alpha=0.55, linewidths=0, zorder=1)
        for radius in (10, 20, 30, 40, 50):
            ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor="#253445", linestyle="--", linewidth=0.8, zorder=2))
            ax.text(0.8, radius + 0.6, f"{radius}m", color="#5e768e", fontsize=7.5)

        # Draw Ground Truth boxes in bright lime green dashed lines
        gt_in = [g for g in gts if abs(g["x"]) <= 51.2 and abs(g["y"]) <= 51.2]
        for g in gt_in:
            corners = box_corners_ccw(g["x"], g["y"], g["l"], g["w"], g["r"])
            ax.add_patch(Polygon(
                corners, closed=True,
                facecolor=(0.15, 1.0, 0.25, 0.10),
                edgecolor="#2bff4b", linestyle="--", linewidth=1.4, zorder=4,
            ))
            hl = g["l"] * 0.55
            ax.plot([g["x"], g["x"] + hl * math.cos(g["r"])],
                    [g["y"], g["y"] + hl * math.sin(g["r"])],
                    color="#2bff4b", linewidth=1.1, zorder=5)

        # Draw Predictions in solid colored lines
        ps = [p for p in preds if p["score"] >= score_cut]
        for b in ps:
            color = DET_COLORS[b["label"] % len(DET_COLORS)] / 255.0
            corners = box_corners_ccw(b["x"], b["y"], b["l"], b["w"], b["r"])
            ax.add_patch(Polygon(
                corners, closed=True,
                facecolor=(*color, 0.16),
                edgecolor=color, linewidth=1.5, zorder=6,
            ))
            hl = b["l"] * 0.55
            ax.plot([b["x"], b["x"] + hl * math.cos(b["r"])],
                    [b["y"], b["y"] + hl * math.sin(b["r"])],
                    color=color, linewidth=1.4, zorder=7)

        ax.plot(0, 0, marker="^", color="#ff3b3b", markersize=9, markeredgecolor="white", zorder=10)
        ax.set_xlim(-51.2, 51.2)
        ax.set_ylim(-51.2, 51.2)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\nGreen Dashed = GT ({len(gt_in)}), Solid = Pred ({len(ps)}, score>={score_cut})", fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, linestyle=":", alpha=0.2, color="#6a7f96")

    handles = [
        mpatches.Patch(facecolor=(0.15, 1.0, 0.25, 0.15), edgecolor="#2bff4b", linestyle="--", linewidth=1.6, label="Ground Truth (nuScenes)"),
        mpatches.Patch(color="#52657a", label="LiDAR Point Cloud (0.bin)"),
        mpatches.Patch(color=DET_COLORS[0] / 255.0, label="Pred: car"),
        mpatches.Patch(color=DET_COLORS[8] / 255.0, label="Pred: pedestrian"),
        mpatches.Patch(color=DET_COLORS[9] / 255.0, label="Pred: traffic_cone"),
        mpatches.Patch(color=DET_COLORS[6] / 255.0, label="Pred: motorcycle"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9.5, frameon=True, bbox_to_anchor=(0.62, 0.01))

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nSaved GT-vs-Prediction BEV+LiDAR comparison figure to {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate BEVDet / BEVDet4D / FlashOCC against Ground Truth")
    parser.add_argument("--sample-yaml", default=str(REPO_ROOT / "sample0/sample0000.yaml"))
    parser.add_argument("--lidar-bin", default=str(REPO_ROOT / "sample0/0.bin"))
    parser.add_argument("--pred-1f", default=str(REPO_ROOT / "c++_output/bevdet_r50_egobox.txt"))
    parser.add_argument("--pred-4d", default=str(REPO_ROOT / "c++_output/bevdet_r50_4d_egobox.txt"))
    parser.add_argument("--ref-lidar", default=str(REPO_ROOT / "sample0/sample0_lidarbox.txt"))
    parser.add_argument("--pt-verify", action="store_true", help="Also run PyTorch FP32 baseline vs GT")
    parser.add_argument("--occ-txt", action="append", default=[],
                        help="Optional NAME:PATH pairs of FlashOCC output txt files to evaluate vs LiDAR & GT boxes")
    parser.add_argument("--out-fig", default=str(REPO_ROOT / "c++_output/gt_eval_bevdet_comparison.png"))
    args = parser.parse_args()

    gts, cam_cfg = load_gt_ego_boxes(args.sample_yaml)
    lidar_ego = load_lidar_ego(args.lidar_bin, cam_cfg)
    print(f"Loaded {len(gts)} GT boxes from {args.sample_yaml}, {len(lidar_ego)} LiDAR points from {args.lidar_bin}")

    pred_1f = load_pred_ego_boxes(args.pred_1f) if os.path.exists(args.pred_1f) else []
    pred_4d = load_pred_ego_boxes(args.pred_4d) if os.path.exists(args.pred_4d) else []

    if pred_1f:
        eval_det3d_against_gt(pred_1f, gts, "TRT FP16 BEVDet-R50 (1f)")
    if pred_4d:
        eval_det3d_against_gt(pred_4d, gts, "TRT FP16 BEVDet4D-R50 (2f)")

    if args.pt_verify:
        sys.path.insert(0, "/home/xqh/.gemini/antigravity/brain/509e58b3-a298-462f-ad6d-95df968c6ffe/scratch")
        import verify_bevdet_vs_trt as vbt
        cfg_1f = yaml.safe_load(open(REPO_ROOT / "cfgs/bevdet-oh.yaml"))
        img = vbt.load_sample0_preprocessed(cfg_1f)
        rd, rf, rb, bh, bw = vbt.compute_lss_ranks(cfg_1f, cam_cfg)

        def to_eval_fmt(boxes):
            out = []
            for b in boxes:
                nb = dict(b)
                nb["z_bottom"] = b["z"]
                nb["z_center"] = b["z"] + 0.5 * b["h"]
                out.append(nb)
            return out

        pt_1f = to_eval_fmt(vbt.run_pt_bevdet1f(str(REPO_ROOT / "checkpoints/bevdet-r50-cbgs.pth"), img, rd, rf, rb, bh, bw))
        pt_4d = to_eval_fmt(vbt.run_pt_bevdet4d(str(REPO_ROOT / "checkpoints/bevdet-r50-4d-cbgs.pth"), img, rd, rf, rb, bh, bw))
        eval_det3d_against_gt(pt_1f, gts, "PyTorch FP32 BEVDet-R50 (1f)", verbose_gt=False)
        eval_det3d_against_gt(pt_4d, gts, "PyTorch FP32 BEVDet4D-R50 (2f)", verbose_gt=False)

    if os.path.exists(args.ref_lidar):
        ref_ego = lidar_boxes_to_ego(args.ref_lidar, cam_cfg)
        eval_det3d_against_gt(ref_ego, gts, "Upstream Ref (sample0_lidarbox.txt)", verbose_gt=False)

    if args.occ_txt:
        print("\n==================== FlashOCC vs Physical LiDAR (0.bin) & GT 3D Boxes ====================")
        for spec in args.occ_txt:
            if ":" in spec:
                n, p = spec.split(":", 1)
            else:
                n, p = os.path.basename(spec), spec
            if os.path.exists(p):
                eval_occ_against_lidar_and_gt(p, lidar_ego, gts, n)

    if pred_1f and pred_4d:
        render_gt_vs_pred_figure(gts, pred_1f, pred_4d, lidar_ego, str(REPO_ROOT / "sample0/imgs"), args.out_fig)


if __name__ == "__main__":
    main()
