import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

OCC_NAMES = [
    "others",               # 0
    "barrier",              # 1
    "bicycle",              # 2
    "bus",                  # 3
    "car",                  # 4
    "construction_vehicle", # 5
    "motorcycle",           # 6
    "pedestrian",           # 7
    "traffic_cone",         # 8
    "trailer",              # 9
    "truck",                # 10
    "driveable_surface",    # 11
    "other_flat",           # 12
    "sidewalk",             # 13
    "terrain",              # 14
    "manmade",              # 15
    "vegetation",           # 16
    "free",                 # 17
]

# Standard Occ3D-nuScenes RGB palette (0-255)
OCC_COLORS = np.array([
    [0, 0, 0],         # 0 others
    [255, 120, 50],    # 1 barrier
    [255, 192, 203],   # 2 bicycle
    [255, 255, 0],     # 3 bus
    [0, 150, 245],     # 4 car
    [0, 255, 255],     # 5 construction_vehicle
    [255, 127, 0],     # 6 motorcycle
    [255, 0, 0],       # 7 pedestrian
    [255, 240, 150],   # 8 traffic_cone
    [135, 60, 0],      # 9 trailer
    [160, 32, 240],    # 10 truck
    [255, 0, 255],     # 11 driveable_surface
    [139, 137, 137],   # 12 other_flat
    [75, 0, 75],       # 13 sidewalk
    [150, 240, 80],    # 14 terrain
    [230, 230, 250],   # 15 manmade
    [0, 175, 0],       # 16 vegetation
    [245, 245, 245],   # 17 free (light gray background)
], dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Visualize FlashOcc C++ TensorRT output")
    parser.add_argument("--input", default="c++_output/bevdet_occ_label_result_cpu.txt")
    parser.add_argument("--img-dir", default="sample0/imgs")
    parser.add_argument("--out", default="c++_output/occ_vis.png")
    args = parser.parse_args()

    occ = np.loadtxt(args.input, dtype=np.int32).reshape(200, 200, 16)

    vals, cnts = np.unique(occ, return_counts=True)
    print("Predicted Occupancy Class Distribution (200x200x16 = 640000 voxels):")
    for v, c in zip(vals, cnts):
        name = OCC_NAMES[v] if 0 <= v < len(OCC_NAMES) else f"unknown_{v}"
        print(f"  {v:2d} ({name:20s}): {c:6d} ({c / occ.size * 100:5.2f}%)")

    # BEV top-down view: highest non-free voxel per (x, y)
    bev = np.full((200, 200), 17, dtype=np.int32)
    for z in range(16):
        mask = occ[:, :, z] != 17
        bev[mask] = occ[:, :, z][mask]
    bev_rgb = OCC_COLORS[np.clip(bev, 0, 17)]

    fig = plt.figure(figsize=(18, 11), facecolor="white")
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.35, 1.35], height_ratios=[1, 1, 0.32], wspace=0.12, hspace=0.18)

    cam_layout = [
        ("CAM_FRONT_LEFT", 0, 0),
        ("CAM_FRONT", 0, 1),
        ("CAM_FRONT_RIGHT", 1, 0),
        ("CAM_BACK_LEFT", 1, 1),
    ]
    # Show all 6 cameras in a 2x3 subgrid on the left? Even better: 3x2 on left columns [0:2]
    plt.close(fig)

    fig = plt.figure(figsize=(19, 10), facecolor="white")
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.4, 1.5], height_ratios=[1, 1, 1], wspace=0.1, hspace=0.22)

    cams = [
        ("CAM_FRONT_LEFT", 0, 0),
        ("CAM_FRONT", 0, 1),
        ("CAM_FRONT_RIGHT", 1, 0),
        ("CAM_BACK_LEFT", 1, 1),
        ("CAM_BACK", 2, 0),
        ("CAM_BACK_RIGHT", 2, 1),
    ]
    for name, r, c in cams:
        ax = fig.add_subplot(gs[r, c])
        img_path = os.path.join(args.img_dir, f"{name}.jpg")
        if os.path.exists(img_path):
            ax.imshow(Image.open(img_path))
        ax.set_title(name, fontsize=10)
        ax.axis("off")

    # BEV panel
    ax_bev = fig.add_subplot(gs[:, 2])
    ax_bev.imshow(np.transpose(bev_rgb, (1, 0, 2)), origin="lower", extent=[-40, 40, -40, 40])
    ax_bev.plot(0, 0, marker="^", color="red", markersize=9, markeredgecolor="black")
    ax_bev.set_title("BEV Occupancy Prediction (Top-Down)\nRange: [-40m, 40m], Ego at (0,0)", fontsize=11)
    ax_bev.set_xlabel("X (m)")
    ax_bev.set_ylabel("Y (m)")
    ax_bev.grid(True, linestyle="--", alpha=0.35, color="gray")

    # 3D voxel scatter panel
    ax_3d = fig.add_subplot(gs[:, 3], projection="3d")
    xs, ys, zs = np.where(occ != 17)
    labels = occ[xs, ys, zs]
    # Subsample slightly if dense for crisp rendering
    if len(xs) > 45000:
        idx = np.linspace(0, len(xs) - 1, 45000, dtype=np.int64)
        xs, ys, zs, labels = xs[idx], ys[idx], zs[idx], labels[idx]
    x_m = xs * 0.4 - 40.0
    y_m = ys * 0.4 - 40.0
    z_m = zs * 0.4 - 1.0
    colors = OCC_COLORS[np.clip(labels, 0, 17)] / 255.0
    ax_3d.scatter(x_m, y_m, z_m, c=colors, s=1.5, marker="s", linewidths=0, alpha=0.9)
    ax_3d.set_xlim(-40, 40)
    ax_3d.set_ylim(-40, 40)
    ax_3d.set_zlim(-1, 5.4)
    ax_3d.set_box_aspect((1, 1, 0.22))
    ax_3d.view_init(elev=35, azim=-120)
    ax_3d.set_title("3D Semantic Occupancy Voxels", fontsize=11)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")

    # Legend for present non-free classes
    present = [v for v in vals if 0 <= v < 17]
    handles = [
        mpatches.Patch(color=OCC_COLORS[v] / 255.0, label=f"{v}: {OCC_NAMES[v]}")
        for v in present
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 8),
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.66, 0.01),
    )

    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
