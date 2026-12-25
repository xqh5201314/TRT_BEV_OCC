#include <cstdio>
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
        printf("  Capbility: %d.%d\n", prop.major, prop.minor);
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


void Boxes2Txt(const std::vector<Box> &boxes, std::string file_name, bool with_vel=false) {
  std::ofstream out_file;
  out_file.open(file_name, std::ios::out);
  if (out_file.is_open()) {
    for (const auto &box : boxes) {
      out_file << box.x << " ";
      out_file << box.y << " ";
      out_file << box.z << " ";
      out_file << box.l << " ";
      out_file << box.w << " ";
      out_file << box.h << " ";
      out_file << box.r << " ";
      if(with_vel){
        out_file << box.vx << " ";
        out_file << box.vy << " ";
      }
      out_file << box.score << " ";
      out_file << box.label << "\n";
    }
  }
  out_file.close();
  return;
};


void Egobox2Lidarbox(const std::vector<Box>& ego_boxes, 
                                        std::vector<Box> &lidar_boxes,
                                        const Eigen::Quaternion<float> &lidar2ego_rot,
                                        const Eigen::Translation3f &lidar2ego_trans){
    for(size_t i = 0; i < ego_boxes.size(); i++){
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

void TestNuscenes(YAML::Node &config, const std::string &override_dataset = "",
                  const std::string &override_outdir = ""){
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
    // Avoid overwriting c++_output txt on every frame during dataset batch eval
    YAML::Node eval_cfg = YAML::Clone(config);
    eval_cfg["is_result_save"] = false;

    DataLoader nuscenes(img_N, img_h, img_w, data_info_path, cams_name);
    BEVDet bevdet(model_config, img_N, nuscenes.get_cams_intrin(), 
            nuscenes.get_cams2ego_rot(), nuscenes.get_cams2ego_trans(), engine_file, eval_cfg);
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
                          bevdet.GetOccVoxelNum() * sizeof(uint8_t));
        }
    }
    if (cnt > 0) {
        double mean_ms = sum_time / cnt;
        printf("[EvalDataset] Finished %d frames | mean infer=%.3f ms (%.1f FPS)\n",
               total_frames, mean_ms, 1000.0 / mean_ms);
    }
}

static void RunPipelineBenchmark(BEVDet &bevdet,
                                 const std::vector<std::vector<char>> &imgs_data,
                                 size_t img_N, int img_w, int img_h,
                                 int num_frames) {
    auto provider = [&](int) -> const std::vector<std::vector<char>>& {
        return imgs_data;
    };

    printf("\n================ Double-Buffer Pipeline Benchmark (%d frames) ================\n", num_frames);

    // 1) CPU JPEG Decode backend (pure CPU decode + async H2D overlapped with GPU TRT)
    {
        DoubleBufferPipeline pipe(bevdet, img_N, img_w, img_h, DecodeBackend::CPU);
        pipe.RunSerial(5, provider); // warmup
        PipelineStats ser = pipe.RunSerial(num_frames, provider);
        pipe.RunPipelined(5, provider); // warmup
        PipelineStats pip = pipe.RunPipelined(num_frames, provider);

        double speedup = ser.avg_frame_ms / pip.avg_frame_ms;
        double hidden_pct = (ser.avg_frame_ms - pip.avg_frame_ms) / std::min(ser.avg_decode_ms, ser.avg_infer_ms) * 100.0;
        printf("[PIPE-CPU]    Serial    : %.3f ms/frame (%.2f FPS) [decode=%.3f + gpu=%.3f]\n",
               ser.avg_frame_ms, ser.fps, ser.avg_decode_ms, ser.avg_infer_ms);
        printf("[PIPE-CPU]    Pipelined : %.3f ms/frame (%.2f FPS) [speedup=%.2fx, overlap_eff=%.1f%%]\n",
               pip.avg_frame_ms, pip.fps, speedup, hidden_pct);
        if (bevdet.GetOccVoxelNum() > 0) {
            bevdet.SaveOccLabel(pipe.GetLastOutput());
        }
    }

#ifdef __HAVE_NVJPEG__
    // 2) NVJPEG Decode backend (CPU Huffman + GPU IDCT/CSC overlapped with GPU TRT)
    {
        DoubleBufferPipeline pipe(bevdet, img_N, img_w, img_h, DecodeBackend::NVJPEG);
        pipe.RunSerial(5, provider); // warmup
        PipelineStats ser = pipe.RunSerial(num_frames, provider);
        pipe.RunPipelined(5, provider); // warmup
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

void TestSample(YAML::Node &config, const std::string &mode = "", int pipe_frames = 50){
    size_t img_N = config["N"].as<size_t>();
    int img_w = config["W"].as<int>();
    int img_h = config["H"].as<int>();
    std::string model_config = config["ModelConfig"].as<std::string>();
    std::string engine_file = config["EngineFile"].as<std::string>();
    YAML::Node camconfig = YAML::LoadFile(config["CamConfig"].as<std::string>()); 
    std::string output_lidarbox = config["OutputLidarBox"]
                                      ? config["OutputLidarBox"].as<std::string>()
                                      : "c++_output/bevdet_lidarbox.txt";
    YAML::Node sample = config["sample"];

    std::vector<std::string> imgs_file;
    std::vector<std::string> imgs_name;
    for(auto file : sample){
        imgs_file.push_back(file.second.as<std::string>());
        imgs_name.push_back(file.first.as<std::string>()); 
    }

    camsData sampleData;
    sampleData.param = camParams(camconfig, img_N, imgs_name);

    BEVDet bevdet(model_config, img_N, sampleData.param.cams_intrin, 
                sampleData.param.cams2ego_rot, sampleData.param.cams2ego_trans, 
                                                    engine_file, config);
    std::vector<std::vector<char>> imgs_data;
    read_sample(imgs_file, imgs_data);

    if (mode == "--pipeline") {
        RunPipelineBenchmark(bevdet, imgs_data, img_N, img_w, img_h, pipe_frames);
        return;
    }

    uchar* imgs_dev = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&imgs_dev, img_N * 3 * img_w * img_h * sizeof(uchar)));
    if (mode == "--bench") {
        // Benchmark CPU JPEG decode
        decode_cpu(imgs_data, imgs_dev, img_w, img_h); // warmup
        auto t0 = high_resolution_clock::now();
        const int dec_iters = 10;
        for (int i = 0; i < dec_iters; ++i) {
            decode_cpu(imgs_data, imgs_dev, img_w, img_h);
        }
        auto t1 = high_resolution_clock::now();
        printf("[BENCH] decode_cpu (6x 1600x900)  : %.3f ms (avg over %d)\n",
               duration<double, std::milli>(t1 - t0).count() / dec_iters, dec_iters);
#ifdef __HAVE_NVJPEG__
        nvjpegDecoder nvdec(img_N, DECODE_BGR);
        nvdec.decode(imgs_data, imgs_dev); // warmup
        auto t2 = high_resolution_clock::now();
        for (int i = 0; i < dec_iters; ++i) {
            nvdec.decode(imgs_data, imgs_dev);
        }
        auto t3 = high_resolution_clock::now();
        printf("[BENCH] nvjpegDecoder (6x 1600x900): %.3f ms (avg over %d)\n",
               duration<double, std::milli>(t3 - t2).count() / dec_iters, dec_iters);
#endif
        decode_cpu(imgs_data, imgs_dev, img_w, img_h);
        sampleData.imgs_dev = imgs_dev;
        bevdet.Benchmark(sampleData, 20, 100, true);
        CHECK_CUDA(cudaFree(imgs_dev));
        RunPipelineBenchmark(bevdet, imgs_data, img_N, img_w, img_h, pipe_frames);
        return;
    }

#ifdef __HAVE_NVJPEG__
    nvjpegDecoder nvdec(img_N, DECODE_BGR);
    nvdec.decode(imgs_data, imgs_dev);
#else
    decode_cpu(imgs_data, imgs_dev, img_w, img_h);
#endif
    sampleData.imgs_dev = imgs_dev;

    int num_runs = (mode == "--frames" && pipe_frames > 0) ? pipe_frames : 1;
    std::vector<Box> ego_boxes;
    for (int f = 0; f < num_runs; ++f) {
        ego_boxes.clear();
        float time = 0.f;
        bevdet.DoInfer(sampleData, ego_boxes, time, f);
    }
    if (bevdet.IsPredDet3D()) {
        std::vector<Box> lidar_boxes;
        Egobox2Lidarbox(ego_boxes, lidar_boxes, sampleData.param.lidar2ego_rot,
                        sampleData.param.lidar2ego_trans);
        Boxes2Txt(lidar_boxes, output_lidarbox, true);
        if (config["is_result_save"] && config["is_result_save"].as<bool>() && config["debug_file_save_path"]) {
            std::string ego_box_path = config["debug_file_save_path"].as<std::string>() + "bevdet_egobox.txt";
            Boxes2Txt(ego_boxes, ego_box_path, true);
        }
        printf("Det3D detected boxes: %zu (saved to %s)\n", lidar_boxes.size(), output_lidarbox.c_str());
    }
    ego_boxes.clear();
    CHECK_CUDA(cudaFree(imgs_dev));
    // bevdet.DoInfer(sampleData, ego_boxes, time); // only for inference time
}

int main(int argc, char **argv){
    // Use blocking sync instead of default spin-wait so host threads do not burn 100% CPU
    // inside cuStreamSynchronize/cudaEventSynchronize while waiting for GPU inference.
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    Getinfo();
    if(argc < 2){
        printf("Need a configure yaml! Exit!\n");
        return 0;
    }
    std::string config_file(argv[1]);
    std::string mode = (argc >= 3) ? std::string(argv[2]) : "";
    int pipe_frames = (argc >= 4) ? std::atoi(argv[3]) : 50;
    YAML::Node config = YAML::LoadFile(config_file);
    printf("Successful load config : %s!\n", config_file.c_str());
    bool testNuscenes = config["TestNuscenes"].as<bool>();
    if (mode == "--eval-dataset") {
        std::string ds_dir = (argc >= 4) ? std::string(argv[3]) : "";
        std::string out_dir = (argc >= 5) ? std::string(argv[4]) : "";
        TestNuscenes(config, ds_dir, out_dir);
    }
    else if(testNuscenes){
        TestNuscenes(config);
    }
    else{
        TestSample(config, mode, pipe_frames);
    }

    return 0;
}