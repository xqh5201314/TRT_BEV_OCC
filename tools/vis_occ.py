import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon, Circle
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

# Standard nuScenes 10-class BEVDet 3D Detection palette
DET_NAMES = [
    "car",                  # 0
    "truck",                # 1
    "construction_vehicle", # 2
    "bus",                  # 3
    "trailer",              # 4
    "barrier",              # 5
    "motorcycle",           # 6
    "bicycle",              # 7
    "pedestrian",           # 8
    "traffic_cone",         # 9
]

DET_COLORS = np.array([
    [0, 210, 255],     # 0 car
    [180, 70, 255],    # 1 truck
    [0, 255, 200],     # 2 construction_vehicle
    [255, 230, 0],     # 3 bus
    [210, 110, 30],    # 4 trailer
    [255, 120, 50],    # 5 barrier
    [255, 140, 0],     # 6 motorcycle
    [255, 105, 180],   # 7 bicycle
    [255, 40, 40],     # 8 pedestrian
    [255, 245, 120],   # 9 traffic_cone
], dtype=np.uint8)


def load_boxes_txt(path: str, score_thresh: float = 0.15):
    """Load boxes from Boxes2Txt output: x y z l w h r [vx vy] score label."""
    boxes = []
    if not path or not os.path.exists(path):
        return boxes
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            vals = [float(p) for p in parts]
            if len(vals) >= 11:
                x, y, z, l, w, h, r, vx, vy, score, label = vals[:11]
            else:
                x, y, z, l, w, h, r, score, label = vals[:9]
                vx, vy = 0.0, 0.0
            if score < score_thresh:
                continue
            boxes.append({
                "x": x, "y": y, "z": z, "l": l, "w": w, "h": h, "r": r,
                "vx": vx, "vy": vy, "score": score, "label": int(round(label)),
            })
    return boxes


def box_corners_bev(b):
    """Return 4x2 rotated BEV corners and front-center heading point."""
    hl, hw = b["l"] * 0.5, b["w"] * 0.5
    local = np.array([
        [ hl,  hw],
        [ hl, -hw],
        [-hl, -hw],
        [-hl,  hw],
    ], dtype=np.float64)
    c, s = np.cos(b["r"]), np.sin(b["r"])
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    corners = local @ rot.T + np.array([b["x"], b["y"]])
    front = np.array([hl * 1.15, 0.0]) @ rot.T + np.array([b["x"], b["y"]])
    return corners, front


def draw_boxes_bev(ax, boxes, dark_bg: bool = False):
    """Render oriented 3D bounding boxes + heading lines + optional velocity arrows on BEV axes."""
    present_labels = set()
    for b in boxes:
        lbl = b["label"]
        present_labels.add(lbl)
        color = (DET_COLORS[lbl % len(DET_COLORS)] / 255.0)
        corners, front = box_corners_bev(b)
        # Subtle dark halo so boxes remain crisp over bright OCC colors
        if not dark_bg:
            ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor="black", linewidth=2.6, zorder=5))
        ax.add_patch(Polygon(
            corners, closed=True,
            facecolor=(*color, 0.22 if dark_bg else 0.12),
            edgecolor=color, linewidth=1.6, zorder=6,
        ))
        ax.plot([b["x"], front[0]], [b["y"], front[1]], color=color, linewidth=1.5, zorder=7)
        speed = np.hypot(b["vx"], b["vy"])
        if speed > 0.3:
            ax.arrow(b["x"], b["y"], b["vx"] * 0.5, b["vy"] * 0.5,
                     head_width=0.5, head_length=0.6, fc="white" if dark_bg else "yellow",
                     ec="black", linewidth=0.5, zorder=8)
    return sorted(present_labels)


def draw_boxes_3d(ax, boxes):
    """Draw 3D wireframe bounding boxes on a matplotlib 3D axes."""
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for b in boxes:
        color = DET_COLORS[b["label"] % len(DET_COLORS)] / 255.0
        corners_2d, _ = box_corners_bev(b)
        z0, z1 = b["z"], b["z"] + b["h"]
        pts = np.vstack([
            np.column_stack([corners_2d, np.full(4, z0)]),
            np.column_stack([corners_2d, np.full(4, z1)]),
        ])
        for i, j in edges:
            ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], [pts[i, 2], pts[j, 2]],
                    color=color, linewidth=1.1, alpha=0.95)


def render_cameras(fig, gs, img_dir):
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
        img_path = os.path.join(img_dir, f"{name}.jpg")
        if os.path.exists(img_path):
            ax.imshow(Image.open(img_path))
        ax.set_title(name, fontsize=10)
        ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description="Unified Visualizer for BEVDet 3D Detection & FlashOCC Occupancy")
    parser.add_argument("--input", default="c++_output/bevdet_occ_label_result_cpu.txt",
                        help="Path to OCC voxel label txt (omit or pass --det-only for pure BEVDet)")
    parser.add_argument("--boxes", default=None,
                        help="Optional path to BEVDet 3D boxes txt (bevdet_egobox.txt or bevdet_lidarbox.txt)")
    parser.add_argument("--det-only", action="store_true",
                        help="Visualize pure BEVDet 3D boxes without loading OCC voxels")
    parser.add_argument("--score-thresh", type=float, default=0.15, help="Score threshold for drawing 3D boxes")
    parser.add_argument("--bev-range", type=float, default=None, help="Half BEV range in meters (default: 40 OCC, 51.2 Det3D)")
    parser.add_argument("--inst-input", default=None, help="Optional Panoptic instance ID txt file")
    parser.add_argument("--shape", nargs=3, type=int, default=[200, 200, 16], metavar=("W", "H", "Z"))
    parser.add_argument("--free-class", type=int, default=17)
    parser.add_argument("--img-dir", default="sample0/imgs")
    parser.add_argument("--out", default="c++_output/occ_vis.png")
    args = parser.parse_args()

    has_occ = (not args.det_only) and bool(args.input) and os.path.exists(args.input)
    boxes = load_boxes_txt(args.boxes, args.score_thresh) if args.boxes else []
    if not has_occ and not boxes:
        raise FileNotFoundError(
            f"Neither OCC file ({args.input}) nor Det3D boxes ({args.boxes}) found."
        )

    if boxes:
        print(f"Loaded {len(boxes)} 3D bounding boxes (score >= {args.score_thresh}) from {args.boxes}")

    # Mode A: Pure BEVDet 3D Object Detection Visualization
    if not has_occ:
        bev_r = args.bev_range if args.bev_range is not None else 51.2
        fig = plt.figure(figsize=(16, 9), facecolor="white")
        gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.85], height_ratios=[1, 1, 1], wspace=0.22, hspace=0.22)
        render_cameras(fig, gs, args.img_dir)

        ax_bev = fig.add_subplot(gs[:, 2])
        ax_bev.set_facecolor("#11161d")
        for radius in (10, 20, 30, 40, 50):
            if radius <= bev_r:
                ax_bev.add_patch(Circle((0, 0), radius, fill=False, edgecolor="#2c3a4a", linestyle="--", linewidth=0.9))
                ax_bev.text(0.8, radius + 0.6, f"{radius}m", color="#6a7f96", fontsize=8)
        present_det = draw_boxes_bev(ax_bev, boxes, dark_bg=True)
        ax_bev.plot(0, 0, marker="^", color="#ff4444", markersize=10, markeredgecolor="white", zorder=10)
        ax_bev.set_xlim(-bev_r, bev_r)
        ax_bev.set_ylim(-bev_r, bev_r)
        ax_bev.set_aspect("equal")
        ax_bev.set_title(f"BEVDet 3D Object Detection ({len(boxes)} boxes)\nRange: [-{bev_r:.1f}m, {bev_r:.1f}m]", fontsize=11)
        ax_bev.set_xlabel("X (m)")
        ax_bev.set_ylabel("Y (m)")
        ax_bev.grid(True, linestyle=":", alpha=0.25, color="#6a7f96")

        handles = [
            mpatches.Patch(color=DET_COLORS[lbl % len(DET_COLORS)] / 255.0,
                           label=f"{lbl}: {DET_NAMES[lbl] if 0 <= lbl < len(DET_NAMES) else f'cls_{lbl}'}")
            for lbl in present_det
        ]
        if handles:
            fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
                       fontsize=9, frameon=True, bbox_to_anchor=(0.68, 0.01))

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        plt.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"Saved BEVDet visualization to {args.out}")
        return

    # Mode B: FlashOCC Occupancy (optionally overlaid with Panoptic IDs and/or BEVDet 3D boxes)
    W, H, Z = args.shape
    free_cls = args.free_class
    bev_r = args.bev_range if args.bev_range is not None else 40.0
    occ = np.loadtxt(args.input, dtype=np.int32).reshape(W, H, Z)

    vals, cnts = np.unique(occ, return_counts=True)
    print(f"Predicted Occupancy Class Distribution ({W}x{H}x{Z} = {occ.size} voxels):")
    for v, c in zip(vals, cnts):
        name = OCC_NAMES[v] if 0 <= v < len(OCC_NAMES) else f"unknown_{v}"
        print(f"  {v:2d} ({name:20s}): {c:6d} ({c / occ.size * 100:5.2f}%)")

    # BEV top-down view: highest non-free voxel per (x, y)
    bev = np.full((W, H), free_cls, dtype=np.int32)
    for z in range(Z):
        mask = occ[:, :, z] != free_cls
        bev[mask] = occ[:, :, z][mask]
    bev_rgb = OCC_COLORS[np.clip(bev, 0, len(OCC_COLORS) - 1)].copy()

    # Optional Panoptic instance coloring for thing voxels
    if args.inst_input and os.path.exists(args.inst_input):
        inst = np.loadtxt(args.inst_input, dtype=np.int32).reshape(W, H, Z)
        inst_bev = inst.max(axis=2)
        n_inst = int(inst_bev.max())
        print(f"Panoptic instances present: {len(np.unique(inst_bev[inst_bev > 0]))} (max id={n_inst})")
        rng = np.random.default_rng(42)
        inst_palette = rng.integers(50, 255, size=(max(n_inst + 1, 2), 3), dtype=np.uint8)
        inst_mask = inst_bev > 0
        bev_rgb[inst_mask] = inst_palette[inst_bev[inst_mask]]

    fig = plt.figure(figsize=(19, 10), facecolor="white")
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.4, 1.5], height_ratios=[1, 1, 1], wspace=0.22, hspace=0.22)
    render_cameras(fig, gs, args.img_dir)

    # BEV panel
    ax_bev = fig.add_subplot(gs[:, 2])
    ax_bev.imshow(np.transpose(bev_rgb, (1, 0, 2)), origin="lower", extent=[-bev_r, bev_r, -bev_r, bev_r])
    present_det = draw_boxes_bev(ax_bev, boxes, dark_bg=False) if boxes else []
    ax_bev.plot(0, 0, marker="^", color="red", markersize=9, markeredgecolor="black", zorder=10)
    title_suffix = f" + {len(boxes)} Det3D Boxes" if boxes else ""
    ax_bev.set_title(f"BEV Occupancy Prediction{title_suffix}\nRange: [-{bev_r:.0f}m, {bev_r:.0f}m], Ego at (0,0)", fontsize=11)
    ax_bev.set_xlabel("X (m)")
    ax_bev.set_ylabel("Y (m)")
    ax_bev.grid(True, linestyle="--", alpha=0.35, color="gray")

    # 3D voxel scatter panel
    ax_3d = fig.add_subplot(gs[:, 3], projection="3d")
    xs, ys, zs = np.where(occ != free_cls)
    labels = occ[xs, ys, zs]
    if len(xs) > 45000:
        idx = np.linspace(0, len(xs) - 1, 45000, dtype=np.int64)
        xs, ys, zs, labels = xs[idx], ys[idx], zs[idx], labels[idx]
    x_m = xs * (2.0 * bev_r / W) - bev_r
    y_m = ys * (2.0 * bev_r / H) - bev_r
    z_m = zs * (6.4 / Z) - 1.0
    colors = OCC_COLORS[np.clip(labels, 0, len(OCC_COLORS) - 1)] / 255.0
    ax_3d.scatter(x_m, y_m, z_m, c=colors, s=1.5, marker="s", linewidths=0, alpha=0.9)
    if boxes:
        draw_boxes_3d(ax_3d, boxes)
    ax_3d.set_xlim(-bev_r, bev_r)
    ax_3d.set_ylim(-bev_r, bev_r)
    ax_3d.set_zlim(-1, 5.4)
    ax_3d.set_box_aspect((1, 1, 0.22))
    ax_3d.view_init(elev=35, azim=-120)
    ax_3d.set_title("3D Semantic Occupancy Voxels" + (" + 3D Boxes" if boxes else ""), fontsize=11)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")

    present = [v for v in vals if 0 <= v < 17]
    handles = [
        mpatches.Patch(color=OCC_COLORS[v] / 255.0, label=f"{v}: {OCC_NAMES[v]}")
        for v in present
    ]
    for lbl in present_det:
        handles.append(mpatches.Patch(
            facecolor="none", edgecolor=DET_COLORS[lbl % len(DET_COLORS)] / 255.0, linewidth=2.0,
            label=f"Box:{DET_NAMES[lbl] if 0 <= lbl < len(DET_NAMES) else lbl}",
        ))
    if handles:
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=min(len(handles), 8),
            fontsize=9,
            frameon=True,
            bbox_to_anchor=(0.66, 0.01),
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
