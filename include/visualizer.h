#pragma once

// ============================================================================
// TRT_BEV_OCC Zero-Python Pure-C++ Visualizer (zlib-only lossless PNG output)
// Renders 6-camera surround mosaic (with 3D box projection), BEV Det3D + LiDAR
// + GT overlay, BEV Occupancy / Panoptic map, and shaded 3D isometric voxels.
// ============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "status.h"
#include "trt_bev_occ_sdk.h"

namespace trt_bev_occ {

struct Point3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct VisCameraImage {
    std::string name;
    int width = 0;
    int height = 0;
    // Pointer to planar BGR [3, H, W] (planar_bgr=true) OR interleaved RGB/BGR [H, W, 3]
    const uint8_t* data = nullptr;
    bool planar_bgr = true;
    bool is_bgr = true;
    CameraCalib calib;
    bool has_calib = false;
};

struct VisualizerOptions {
    std::string title = "TRT_BEV_OCC C++ Perception";
    float score_thresh = 0.25f;
    float bev_range_m = 51.2f;       // Half-width of BEV Det3D view in meters
    float occ_x_min = -40.0f;
    float occ_x_max = 40.0f;
    float occ_y_min = -40.0f;
    float occ_y_max = 40.0f;
    float occ_z_min = -1.0f;
    float occ_z_max = 5.4f;
    uint8_t occ_free_label = 17;
    float infer_ms = 0.0f;
    bool draw_cam_boxes = true;
    bool draw_velocity = true;
    bool draw_legend = true;
};

struct VisSceneInput {
    std::vector<VisCameraImage> cameras;        // Optional 6-cam views
    std::vector<Detection3D> pred_boxes;        // Ego-frame predicted 3D boxes
    std::vector<Detection3D> gt_boxes;          // Optional ego-frame GT boxes (dashed)
    std::vector<Point3f> lidar_points;          // Optional ego-frame LiDAR points

    const uint8_t* occ_labels = nullptr;        // Optional [occ_w * occ_h * occ_z]
    const int32_t* panoptic_ids = nullptr;      // Optional [occ_w * occ_h * occ_z]
    int occ_w = 0;
    int occ_h = 0;
    int occ_z = 0;
    int panoptic_instances = 0;
};

// Lossless RGB PNG writer (uses only zlib — zero OpenCV / Python dependency)
Status WritePngRgb(const std::string& output_path, int width, int height,
                   const uint8_t* rgb_interleaved);

// Render unified perception dashboard (auto-selects Det3D / OCC / Panoptic / Joint layout)
Status RenderPerceptionPng(const VisSceneInput& scene,
                           const VisualizerOptions& opts,
                           const std::string& output_path);

// Load nuScenes binary LiDAR sweep (float32 x 5 or x 4) and optionally transform lidar->ego
Status LoadLidarBin(const std::string& bin_path,
                    std::vector<Point3f>& out_points,
                    const float* lidar2ego_quat_wxyz = nullptr,
                    const float* lidar2ego_trans_xyz = nullptr,
                    int floats_per_point = 5);

// Load ego-frame boxes from whitespace-separated txt: x y z l w h yaw [vx vy] score label
Status LoadBoxesTxt(const std::string& txt_path, std::vector<Detection3D>& out_boxes);

}  // namespace trt_bev_occ
