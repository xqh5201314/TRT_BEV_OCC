#!/usr/bin/env python3
"""Prepare DataLoader-compatible YAML infos (`time_sequence.yaml` + `samples_info/sampleXXXX.yaml`)
directly from a local nuScenes dataset (`v1.0-mini` or `v1.0-trainval`).

Generates exact chronological scene sequences so 4D / 4D-Stereo models receive real temporal motion,
pointing directly to the original camera JPEGs and LiDAR `.pcd.bin` without copying raw data.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import mini_train, mini_val, val as full_val
from pyquaternion import Quaternion

CAMS = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
]

NAME_MAPPING = {
    "movable_object.barrier": ("barrier", 5),
    "vehicle.bicycle": ("bicycle", 7),
    "vehicle.bus.bendy": ("bus", 3),
    "vehicle.bus.rigid": ("bus", 3),
    "vehicle.car": ("car", 0),
    "vehicle.construction": ("construction_vehicle", 2),
    "vehicle.motorcycle": ("motorcycle", 6),
    "human.pedestrian.adult": ("pedestrian", 8),
    "human.pedestrian.child": ("pedestrian", 8),
    "human.pedestrian.construction_worker": ("pedestrian", 8),
    "human.pedestrian.police_officer": ("pedestrian", 8),
    "movable_object.trafficcone": ("traffic_cone", 9),
    "vehicle.trailer": ("trailer", 4),
    "vehicle.truck": ("truck", 1),
}


def main():
    parser = argparse.ArgumentParser(description="Export nuScenes split to TRT_BEV_OCC DataLoader YAML format")
    parser.add_argument("--dataroot", required=True, help="Path to nuScenes root (containing samples/ and v1.0-*)")
    parser.add_argument("--version", default="v1.0-mini", choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--split", default="mini_val", choices=["mini_val", "mini_train", "mini_all", "val"])
    parser.add_argument("--out-dir", required=True, help="Output directory (will create samples_info/ + time_sequence.yaml)")
    args = parser.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    if args.split == "mini_val":
        target_scenes = set(mini_val)
    elif args.split == "mini_train":
        target_scenes = set(mini_train)
    elif args.split == "mini_all":
        target_scenes = set(s["name"] for s in nusc.scene)
    else:
        target_scenes = set(full_val)

    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples_info"
    samples_dir.mkdir(parents=True, exist_ok=True)

    meta_list = []
    idx = 0
    for scene in nusc.scene:
        if scene["name"] not in target_scenes:
            continue
        tok = scene["first_sample_token"]
        while tok:
            sample = nusc.get("sample", tok)
            lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
            lidar_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])

            # Use CAM_FRONT_LEFT ego2global as key-ego pose (matching BEVDet prepare_inputs ego2globals[:, 0])
            cfl_sd = nusc.get("sample_data", sample["data"]["CAM_FRONT_LEFT"])
            cfl_pose = nusc.get("ego_pose", cfl_sd["ego_pose_token"])

            cams_dict = {}
            for cname in CAMS:
                sd = nusc.get("sample_data", sample["data"][cname])
                cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
                ep = nusc.get("ego_pose", sd["ego_pose_token"])
                cams_dict[cname] = {
                    "data_path": str(Path(args.dataroot) / sd["filename"]),
                    "type": cname,
                    "sample_data_token": sd["token"],
                    "timestamp": int(sd["timestamp"]),
                    "sensor2ego_translation": [float(v) for v in cs["translation"]],
                    "sensor2ego_rotation": [float(v) for v in cs["rotation"]],
                    "ego2global_translation": [float(v) for v in ep["translation"]],
                    "ego2global_rotation": [float(v) for v in ep["rotation"]],
                    "cam_intrinsic": [[float(x) for x in row] for row in cs["camera_intrinsic"]],
                }

            # Also store GT 3D boxes in key-ego frame (for fast GT/LiDAR inspection alongside official NuScenesEval)
            e2g_rot = Quaternion(cfl_pose["rotation"])
            e2g_trans = np.array(cfl_pose["translation"], dtype=np.float64)
            g2e_rot = e2g_rot.inverse

            ann_boxes, ann_labels, ann_pts = [], [], []
            for atok in sample["anns"]:
                ann = nusc.get("sample_annotation", atok)
                if ann["category_name"] not in NAME_MAPPING:
                    continue
                _, cls_id = NAME_MAPPING[ann["category_name"]]
                box = nusc.get_box(atok)
                vel = nusc.box_velocity(atok)
                vel = np.nan_to_num(vel, nan=0.0)
                box.translate(-e2g_trans)
                box.rotate(g2e_rot)
                vel_ego = g2e_rot.rotate(vel)
                yaw = float(box.orientation.yaw_pitch_roll[0])
                w, l, h = float(box.wlh[0]), float(box.wlh[1]), float(box.wlh[2])
                ann_boxes.append([
                    float(box.center[0]), float(box.center[1]), float(box.center[2]),
                    l, w, h, yaw, float(vel_ego[0]), float(vel_ego[1]),
                ])
                ann_labels.append(int(cls_id))
                ann_pts.append(int(ann["num_lidar_pts"]))

            sample_yaml = {
                "token": sample["token"],
                "scene_token": scene["token"],
                "scene_name": scene["name"],
                "timestamp": int(sample["timestamp"]),
                "lidar_path": str(Path(args.dataroot) / lidar_sd["filename"]),
                "lidar2ego_translation": [float(v) for v in lidar_cs["translation"]],
                "lidar2ego_rotation": [float(v) for v in lidar_cs["rotation"]],
                "ego2global_translation": [float(v) for v in cfl_pose["translation"]],
                "ego2global_rotation": [float(v) for v in cfl_pose["rotation"]],
                "lidar_ego2global_translation": [float(v) for v in lidar_pose["translation"]],
                "lidar_ego2global_rotation": [float(v) for v in lidar_pose["rotation"]],
                "cams": cams_dict,
                "ann_infos": [ann_boxes, ann_labels],
                "num_lidar_pts": ann_pts,
            }
            with open(samples_dir / f"sample{idx:04d}.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(sample_yaml, f, sort_keys=False)

            meta_list.append({
                "idx": idx,
                "sample_token": sample["token"],
                "scene_token": scene["token"],
                "scene_name": scene["name"],
                "ego2global_translation": sample_yaml["ego2global_translation"],
                "ego2global_rotation": sample_yaml["ego2global_rotation"],
                "lidar2ego_translation": sample_yaml["lidar2ego_translation"],
                "lidar2ego_rotation": sample_yaml["lidar2ego_rotation"],
                "lidar_path": sample_yaml["lidar_path"],
            })
            idx += 1
            tok = sample["next"]

    with open(out_dir / "time_sequence.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"time_sequence": list(range(idx))}, f)
    with open(out_dir / "eval_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_list, f, indent=2)

    print(f"[prepare_nuscenes_infos] Exported {idx} samples across {len(target_scenes)} scenes "
          f"({args.version}/{args.split}) -> {out_dir}")


if __name__ == "__main__":
    main()
