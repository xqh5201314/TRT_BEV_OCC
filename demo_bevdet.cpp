#include <cstdio>
#include <cstdlib>
#include <string>
#include <iostream>
#include <fstream>
#include <thread>
#include <chrono>
#include <cassert>
#include <sys/stat.h>
#include <sys/types.h>

#include <yaml-cpp/yaml.h>
#include "bevdet.h"
#include "cpu_jpegdecoder.h"
#include "pipeline.h"
#include "visualizer.h"
#ifdef __HAVE_NVJPEG__
#include "nvjpegdecoder.h"
#endif

using std::chrono::duration;
using std::chrono::high_resolution_clock;

void Getinfo(void) {
    cudaDeviceProp prop;

    int count = 0;
    cudaGetDeviceCount(&count);
    printf("\nGPU has cuda devices: %d\n", count);
    for (int i = 0; i < count; ++i) {
        cudaGetDeviceProperties(&prop, i);
        printf("----device id: %d info----\n", i);
        printf("  GPU : %s \n", prop.name);
        printf("  Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Global memory: %luMB\n", prop.totalGlobalMem >> 20);
        printf("  Const memory: %luKB\n", prop.totalConstMem >> 10);
        printf("  Shared memory in a block: %luKB\n", prop.sharedMemPerBlock >> 10);
        printf("  warp size: %d\n", prop.warpSize);
        printf("  threads in a block: %d\n", prop.maxThreadsPerBlock);
        printf("  block dim: (%d,%d,%d)\n", prop.maxThreadsDim[0],
                prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("  grid dim: (%d,%d,%d)\n", prop.maxGridSize[0], prop.maxGridSize[1],
                prop.maxGridSize[2]);
    }
    printf("\n");
}

void Boxes2Txt(const std::vector<Box> &boxes, std::string file_name, bool with_vel = false) {
    std::ofstream out_file(file_name, std::ios::out);
    if (out_file.is_open()) {
        for (const auto &box : boxes) {
            out_file << box.x << " " << box.y << " " << box.z << " "
                     << box.l << " " << box.w << " " << box.h << " "
                     << box.r << " ";
            if (with_vel) {
                out_file << box.vx << " " << box.vy << " ";
            }
            out_file << box.score << " " << box.label << "\n";
        }
    }
}

void Egobox2Lidarbox(const std::vector<Box>& ego_boxes,
                     std::vector<Box> &lidar_boxes,
                     const Eigen::Quaternion<float> &lidar2ego_rot,
                     const Eigen::Translation3f &lidar2ego_trans) {
    for (size_t i = 0; i < ego_boxes.size(); i++) {
        Box b = ego_boxes[i];
        Eigen::Vector3f center(b.x, b.y, b.z);
        center -= lidar2ego_trans.translation();
        center = lidar2ego_rot.inverse().matrix() * center;
        b.r -= lidar2ego_rot.matrix().eulerAngles(0, 1, 2).z();
        b.x = center.x();
        b.y = center.y();
        b.z = center.z();
        lidar_boxes.push_back(b);
    }
}

static void MakeDirs(const std::string &dir) {
    if (dir.empty()) return;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (!cur.empty() && cur != "/") {
                mkdir(cur.c_str(), 0755);
            }
        }
    }
}

static void MakeParentDir(const std::string &filepath) {
    size_t pos = filepath.find_last_of('/');
    if (pos != std::string::npos) {
        MakeDirs(filepath.substr(0, pos));
    }
}

static void LoadGtBoxesFromYaml(const std::string &yaml_path,
                                std::vector<trt_bev_occ::Detection3D> &gt_boxes) {
    try {
        YAML::Node root = YAML::LoadFile(yaml_path);
        if (!root["ann_infos"] || root["ann_infos"].size() < 2) return;
        YAML::Node raw_boxes = root["ann_infos"][0];
        YAML::Node raw_labels = root["ann_infos"][1];
        size_t n = std::min(raw_boxes.size(), raw_labels.size());
        for (size_t i = 0; i < n; ++i) {
            YAML::Node b = raw_boxes[i];
            if (b.size() < 7) continue;
            trt_bev_occ::Detection3D d;
            d.x = b[0].as<float>();
            d.y = b[1].as<float>();
            float z_center = b[2].as<float>();
            d.l = b[3].as<float>();
            d.w = b[4].as<float>();
            d.h = b[5].as<float>();
            d.z = z_center - 0.5f * d.h;
            d.yaw = b[6].as<float>();
            if (b.size() >= 9) {
                d.vx = b[7].as<float>();
                d.vy = b[8].as<float>();
            }
            d.score = 1.0f;
            d.label = raw_labels[i].as<int32_t>();
            gt_boxes.push_back(d);
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "[Vis] Warning: failed parsing GT YAML %s: %s\n", yaml_path.c_str(), e.what());
    }
}

struct CliOptions {
    std::string config_file;
    std::string mode;
    int pipe_frames = 50;
    int num_frames = 1;
    std::string eval_ds_dir;
    std::string eval_out_dir;
    std::string vis_out_path;
    std::string lidar_bin_path;
    std::string gt_path;
    float vis_score_thresh = 0.25f;
};

int TestNuscenes(YAML::Node &config, const std::string &override_dataset = "",
                 const std::string &override_outdir = "") {
    size_t img_N = config["N"].as<size_t>();
    int img_w = config["W"].as<int>();
    int img_h = config["H"].as<int>();
    std::string data_info_path = override_dataset.empty()
                                     ? config["dataset_info"].as<std::string>()
                                     : override_dataset;
    std::string model_config = config["ModelConfig"].as<std::string>();
    std::string engine_file = config["EngineFile"].as<std::string>();
    std::string output_dir = override_outdir.empty()
                                 ? config["OutputDir"].as<std::string>()
                                 : override_outdir;
    std::vector<std::string> cams_name = config["cams"].as<std::vector<std::string>>();

    MakeDirs(output_dir);
    YAML::Node eval_cfg = YAML::Clone(config);
    eval_cfg["is_result_save"] = false;

    DataLoader nuscenes(img_N, img_h, img_w, data_info_path, cams_name);
    BEVDet bevdet(model_config, img_N, nuscenes.get_cams_intrin(),
                  nuscenes.get_cams2ego_rot(), nuscenes.get_cams2ego_trans(), engine_file, eval_cfg);
    if (!bevdet.IsReady()) {
        fprintf(stderr, "[ERROR] BEVDet init failed: %s\n", bevdet.InitStatus().ToString().c_str());
        return 1;
    }

    std::vector<Box> ego_boxes;
    double sum_time = 0;
    int cnt = 0;
    int total_frames = nuscenes.size();
    printf("[EvalDataset] Running %d frames from %s -> %s\n",
           total_frames, data_info_path.c_str(), output_dir.c_str());
    for (int i = 0; i < total_frames; i++) {
        ego_boxes.clear();
        float time = 0.f;
        bevdet.DoInfer(nuscenes.data(i), ego_boxes, time, i);
        if (i != 0) {
            sum_time += time;
            cnt++;
        }
        if (bevdet.IsPredDet3D()) {
            Boxes2Txt(ego_boxes, output_dir + "/bevdet_egoboxes_" + std::to_string(i) + ".txt", true);
        }
        if (bevdet.IsPredOcc() && bevdet.GetOccLabelHost() && bevdet.GetOccVoxelNum() > 0) {
            std::ofstream occ_out(output_dir + "/occ_label_" + std::to_string(i) + ".bin",
                                  std::ios::out | std::ios::binary);
            occ_out.write(reinterpret_cast<const char*>(bevdet.GetOccLabelHost()),
                          static_cast<std::streamsize>(bevdet.GetOccVoxelNum() * sizeof(uint8_t)));
        }
    }
    if (cnt > 0) {
        double mean_ms = sum_time / cnt;
        printf("[EvalDataset] Finished %d frames | mean infer=%.3f ms (%.1f FPS)\n",
               total_frames, mean_ms, 1000.0 / mean_ms);
    }
    return 0;
}

static void RunPipelineBenchmark(BEVDet &bevdet,
                                 const std::vector<std::vector<char>> &imgs_data,
                                 size_t img_N, int img_w, int img_h,
                                 int num_frames) {
    auto provider = [&](int) -> const std::vector<std::vector<char>>& {
        return imgs_data;
    };

    printf("\n================ Double-Buffer Pipeline Benchmark (%d frames) ================\n", num_frames);
    {
        DoubleBufferPipeline pipe(bevdet, img_N, img_w, img_h, DecodeBackend::CPU);
        pipe.RunSerial(5, provider);
        PipelineStats ser = pipe.RunSerial(num_frames, provider);
        pipe.RunPipelined(5, provider);
        PipelineStats pip = pipe.RunPipelined(num_frames, provider);

        double speedup = ser.avg_frame_ms / pip.avg_frame_ms;
        double hidden_pct = (ser.avg_frame_ms - pip.avg_frame_ms) / std::min(ser.avg_decode_ms, ser.avg_infer_ms) * 100.0;
        printf("[PIPE-CPU]    Serial    : %.3f ms/frame (%.2f FPS) [decode=%.3f + gpu=%.3f]\n",
               ser.avg_frame_ms, ser.fps, ser.avg_decode_ms, ser.avg_infer_ms);
        printf("[PIPE-CPU]    Pipelined : %.3f ms/frame (%.2f FPS) [speedup=%.2fx, overlap_eff=%.1f%%]\n",
               pip.avg_frame_ms, pip.fps, speedup, hidden_pct);
        if (bevdet.GetOccVoxelNum() > 0 && pipe.GetLastOutput()) {
            bevdet.SaveOccLabel(pipe.GetLastOutput());
        }
    }

#ifdef __HAVE_NVJPEG__
    {
        DoubleBufferPipeline pipe(bevdet, img_N, img_w, img_h, DecodeBackend::NVJPEG);
        pipe.RunSerial(5, provider);
        PipelineStats ser = pipe.RunSerial(num_frames, provider);
        pipe.RunPipelined(5, provider);
        PipelineStats pip = pipe.RunPipelined(num_frames, provider);

        double speedup = ser.avg_frame_ms / pip.avg_frame_ms;
        double hidden_pct = (ser.avg_frame_ms - pip.avg_frame_ms) / std::min(ser.avg_decode_ms, ser.avg_infer_ms) * 100.0;
        printf("[PIPE-NVJPEG] Serial    : %.3f ms/frame (%.2f FPS) [decode=%.3f + gpu=%.3f]\n",
               ser.avg_frame_ms, ser.fps, ser.avg_decode_ms, ser.avg_infer_ms);
        printf("[PIPE-NVJPEG] Pipelined : %.3f ms/frame (%.2f FPS) [speedup=%.2fx, overlap_eff=%.1f%%]\n",
               pip.avg_frame_ms, pip.fps, speedup, hidden_pct);
    }
#endif
    printf("===============================================================================\n\n");
}

int TestSample(YAML::Node &config, const CliOptions &cli) {
    size_t img_N = config["N"].as<size_t>();
    int img_w = config["W"].as<int>();
    int img_h = config["H"].as<int>();
    std::string model_config = config["ModelConfig"].as<std::string>();
    std::string engine_file = config["EngineFile"].as<std::string>();
    std::string cam_cfg_path = config["CamConfig"].as<std::string>();
    YAML::Node camconfig = YAML::LoadFile(cam_cfg_path);
    std::string output_lidarbox = config["OutputLidarBox"]
                                      ? config["OutputLidarBox"].as<std::string>()
                                      : "c++_output/bevdet_lidarbox.txt";
    YAML::Node sample = config["sample"];

    std::vector<std::string> imgs_file;
    std::vector<std::string> imgs_name;
    for (auto file : sample) {
        imgs_file.push_back(file.second.as<std::string>());
        imgs_name.push_back(file.first.as<std::string>());
    }

    camsData sampleData;
    sampleData.param = camParams(camconfig, img_N, imgs_name);

    BEVDet bevdet(model_config, img_N, sampleData.param.cams_intrin,
                  sampleData.param.cams2ego_rot, sampleData.param.cams2ego_trans,
                  engine_file, config);
    if (!bevdet.IsReady()) {
        fprintf(stderr, "[ERROR] BEVDet init failed: %s\n", bevdet.InitStatus().ToString().c_str());
        return 1;
    }

    std::vector<std::vector<char>> imgs_data;
    read_sample(imgs_file, imgs_data);

    if (cli.mode == "--pipeline") {
        RunPipelineBenchmark(bevdet, imgs_data, img_N, img_w, img_h, cli.pipe_frames);
        return 0;
    }

    uchar* imgs_dev = nullptr;
    size_t raw_bytes = img_N * 3 * static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * sizeof(uchar);
    CHECK_CUDA(cudaMalloc((void**)&imgs_dev, raw_bytes));

    if (cli.mode == "--bench") {
        decode_cpu(imgs_data, imgs_dev, img_w, img_h);
        auto t0 = high_resolution_clock::now();
        const int dec_iters = 10;
        for (int i = 0; i < dec_iters; ++i) {
            decode_cpu(imgs_data, imgs_dev, img_w, img_h);
        }
        auto t1 = high_resolution_clock::now();
        printf("[BENCH] decode_cpu (6x %dx%d)  : %.3f ms (avg over %d)\n",
               img_w, img_h, duration<double, std::milli>(t1 - t0).count() / dec_iters, dec_iters);
#ifdef __HAVE_NVJPEG__
        nvjpegDecoder nvdec(img_N, DECODE_BGR);
        nvdec.decode(imgs_data, imgs_dev);
        auto t2 = high_resolution_clock::now();
        for (int i = 0; i < dec_iters; ++i) {
            nvdec.decode(imgs_data, imgs_dev);
        }
        auto t3 = high_resolution_clock::now();
        printf("[BENCH] nvjpegDecoder (6x %dx%d): %.3f ms (avg over %d)\n",
               img_w, img_h, duration<double, std::milli>(t3 - t2).count() / dec_iters, dec_iters);
#endif
        decode_cpu(imgs_data, imgs_dev, img_w, img_h);
        sampleData.imgs_dev = imgs_dev;
        bevdet.Benchmark(sampleData, 20, 100, true);
        CHECK_CUDA(cudaFree(imgs_dev));
        RunPipelineBenchmark(bevdet, imgs_data, img_N, img_w, img_h, cli.pipe_frames);
        return 0;
    }

#ifdef __HAVE_NVJPEG__
    nvjpegDecoder nvdec(img_N, DECODE_BGR);
    nvdec.decode(imgs_data, imgs_dev);
#else
    decode_cpu(imgs_data, imgs_dev, img_w, img_h);
#endif
    sampleData.imgs_dev = imgs_dev;

    std::vector<Box> ego_boxes;
    float last_infer_ms = 0.0f;
    for (int f = 0; f < std::max(1, cli.num_frames); ++f) {
        ego_boxes.clear();
        bevdet.DoInfer(sampleData, ego_boxes, last_infer_ms, f);
    }

    if (bevdet.IsPredDet3D()) {
        std::vector<Box> lidar_boxes;
        Egobox2Lidarbox(ego_boxes, lidar_boxes, sampleData.param.lidar2ego_rot,
                        sampleData.param.lidar2ego_trans);
        MakeParentDir(output_lidarbox);
        Boxes2Txt(lidar_boxes, output_lidarbox, true);
        if (config["is_result_save"] && config["is_result_save"].as<bool>() && config["debug_file_save_path"]) {
            std::string ego_box_path = config["debug_file_save_path"].as<std::string>() + "bevdet_egobox.txt";
            MakeParentDir(ego_box_path);
            Boxes2Txt(ego_boxes, ego_box_path, true);
        }
        printf("Det3D detected boxes: %zu (saved to %s)\n", lidar_boxes.size(), output_lidarbox.c_str());
    }

    // Zero-Python Pure-C++ Visualization!
    if (!cli.vis_out_path.empty()) {
        auto vt0 = high_resolution_clock::now();
        MakeParentDir(cli.vis_out_path);

        std::vector<uint8_t> host_imgs(raw_bytes);
        CHECK_CUDA(cudaMemcpy(host_imgs.data(), imgs_dev, raw_bytes, cudaMemcpyDeviceToHost));

        trt_bev_occ::VisSceneInput scene;
        size_t cam_stride = static_cast<size_t>(3) * img_w * img_h;
        scene.cameras.resize(img_N);
        for (size_t i = 0; i < img_N; ++i) {
            auto &cam = scene.cameras[i];
            cam.name = (i < imgs_name.size()) ? imgs_name[i] : ("CAM_" + std::to_string(i));
            cam.width = img_w;
            cam.height = img_h;
            cam.data = host_imgs.data() + i * cam_stride;
            cam.planar_bgr = true;
            cam.is_bgr = true;
            if (i < sampleData.param.cams_intrin.size()) {
                cam.has_calib = true;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        cam.calib.intrin[r * 3 + c] = sampleData.param.cams_intrin[i](r, c);
                    }
                }
                const auto &q = sampleData.param.cams2ego_rot[i];
                cam.calib.sensor2ego_quat[0] = q.w();
                cam.calib.sensor2ego_quat[1] = q.x();
                cam.calib.sensor2ego_quat[2] = q.y();
                cam.calib.sensor2ego_quat[3] = q.z();
                const auto &t = sampleData.param.cams2ego_trans[i].translation();
                cam.calib.sensor2ego_trans[0] = t.x();
                cam.calib.sensor2ego_trans[1] = t.y();
                cam.calib.sensor2ego_trans[2] = t.z();
            }
        }

        for (const auto &b : ego_boxes) {
            trt_bev_occ::Detection3D d;
            d.x = b.x; d.y = b.y; d.z = b.z;
            d.l = b.l; d.w = b.w; d.h = b.h;
            d.yaw = b.r; d.vx = b.vx; d.vy = b.vy;
            d.score = b.score; d.label = b.label;
            scene.pred_boxes.push_back(d);
        }

        if (bevdet.IsPredOcc() && bevdet.GetOccLabelHost() && bevdet.GetOccVoxelNum() > 0) {
            scene.occ_labels = bevdet.GetOccLabelHost();
            scene.occ_w = bevdet.GetBevW();
            scene.occ_h = bevdet.GetBevH();
            scene.occ_z = bevdet.GetOccZ();
            if (bevdet.IsPredPanoptic() && bevdet.GetPanopticInstHost()) {
                scene.panoptic_ids = bevdet.GetPanopticInstHost();
                scene.panoptic_instances = bevdet.GetLastPanopticInstances();
            }
        }

        if (!cli.lidar_bin_path.empty()) {
            const auto &lq = sampleData.param.lidar2ego_rot;
            const auto &lt = sampleData.param.lidar2ego_trans.translation();
            float q_arr[4] = {lq.w(), lq.x(), lq.y(), lq.z()};
            float t_arr[3] = {lt.x(), lt.y(), lt.z()};
            auto lst = trt_bev_occ::LoadLidarBin(cli.lidar_bin_path, scene.lidar_points, q_arr, t_arr, 5);
            if (!lst.ok()) {
                fprintf(stderr, "[Vis] Warning: %s\n", lst.ToString().c_str());
            }
        }

        if (!cli.gt_path.empty()) {
            if (cli.gt_path.size() >= 5 &&
                (cli.gt_path.substr(cli.gt_path.size() - 5) == ".yaml" ||
                 cli.gt_path.substr(cli.gt_path.size() - 4) == ".yml")) {
                LoadGtBoxesFromYaml(cli.gt_path, scene.gt_boxes);
            } else {
                auto gst = trt_bev_occ::LoadBoxesTxt(cli.gt_path, scene.gt_boxes);
                if (!gst.ok()) fprintf(stderr, "[Vis] Warning: %s\n", gst.ToString().c_str());
            }
        }

        trt_bev_occ::VisualizerOptions vopts;
        vopts.title = "TRT_BEV_OCC Pure-C++ | " + cli.config_file;
        vopts.score_thresh = cli.vis_score_thresh;
        vopts.infer_ms = last_infer_ms;

        auto vst = trt_bev_occ::RenderPerceptionPng(scene, vopts, cli.vis_out_path);
        auto vt1 = high_resolution_clock::now();
        if (!vst.ok()) {
            fprintf(stderr, "[Vis] ERROR: %s\n", vst.ToString().c_str());
            CHECK_CUDA(cudaFree(imgs_dev));
            return 1;
        }
        printf("[Vis] Pure-C++ PNG rendered -> %s (%.1f ms, zero Python!)\n",
               cli.vis_out_path.c_str(), duration<double, std::milli>(vt1 - vt0).count());
    }

    CHECK_CUDA(cudaFree(imgs_dev));
    return 0;
}

int main(int argc, char **argv) {
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    Getinfo();
    if (argc < 2) {
        printf("Usage: ./bevdemo <config.yaml> [options]\n"
               "  --bench [frames]               Full GPU + Pipeline latency benchmark\n"
               "  --pipeline [frames]            Double-buffer pipeline benchmark\n"
               "  --frames <N>                   Run N sequential frames (e.g. 2 for 4D/Stereo)\n"
               "  --eval-dataset <dir> <out>     Batch dataset evaluation\n"
               "  --vis <out.png>                Render Pure-C++ dashboard PNG (zero Python!)\n"
               "  --lidar <0.bin>                Optional LiDAR sweep overlay for --vis\n"
               "  --gt <sample.yaml|boxes.txt>   Optional GT 3D box overlay for --vis\n"
               "  --score <thresh>               Det3D visualization score threshold (default 0.25)\n");
        return 0;
    }

    CliOptions cli;
    cli.config_file = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--bench" || arg == "--pipeline") {
            cli.mode = arg;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cli.pipe_frames = std::max(1, std::atoi(argv[++i]));
            }
        } else if (arg == "--frames" && i + 1 < argc) {
            cli.num_frames = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--eval-dataset") {
            cli.mode = arg;
            if (i + 1 < argc && argv[i + 1][0] != '-') cli.eval_ds_dir = argv[++i];
            if (i + 1 < argc && argv[i + 1][0] != '-') cli.eval_out_dir = argv[++i];
        } else if (arg == "--vis" && i + 1 < argc) {
            cli.vis_out_path = argv[++i];
        } else if (arg == "--lidar" && i + 1 < argc) {
            cli.lidar_bin_path = argv[++i];
        } else if (arg == "--gt" && i + 1 < argc) {
            cli.gt_path = argv[++i];
        } else if (arg == "--score" && i + 1 < argc) {
            cli.vis_score_thresh = static_cast<float>(std::atof(argv[++i]));
        }
    }

    YAML::Node config = YAML::LoadFile(cli.config_file);
    printf("Successful load config : %s!\n", cli.config_file.c_str());
    bool testNuscenes = config["TestNuscenes"] ? config["TestNuscenes"].as<bool>() : false;
    if (cli.mode == "--eval-dataset") {
        return TestNuscenes(config, cli.eval_ds_dir, cli.eval_out_dir);
    } else if (testNuscenes && cli.vis_out_path.empty() && cli.mode.empty()) {
        return TestNuscenes(config);
    } else {
        return TestSample(config, cli);
    }
}
