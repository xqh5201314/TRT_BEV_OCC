#include <iostream>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <cuda_fp16.h>

#include <thrust/sort.h>
#include <thrust/functional.h>

#include "bevdet.h"

#include "alignbev_plugin.h"
#include "bevpool_plugin.h"
#include "preprocess_plugin.h"
#include "gatherbev_plugin.h"
#include "debug.h"

using std::chrono::duration;
using std::chrono::high_resolution_clock;


BEVDet::BEVDet(const std::string &config_file, int n_img,               
               std::vector<Eigen::Matrix3f> _cams_intrin, 
               std::vector<Eigen::Quaternion<float>> _cams2ego_rot, 
               std::vector<Eigen::Translation3f> _cams2ego_trans,
               const std::string &engine_file,
               YAML::Node &config) : 
               cams_intrin(_cams_intrin), 
               cams2ego_rot(_cams2ego_rot), 
               cams2ego_trans(_cams2ego_trans),
               cam_params_host(nullptr)
               {

    is_load_input_from_torch = config["is_load_input_from_torch"].as<bool>();
    is_result_save = config["is_result_save"].as<bool>();
    debug_file_save_path = config["debug_file_save_path"].as<std::string>();
    debug_in_from_torch_path = config["debug_in_from_torch_path"].as<std::string>();

    InitParams(config_file);
    if(n_img != N_img){
        printf("BEVDet need %d images, but given %d images!", N_img, n_img);
    }
    auto start = high_resolution_clock::now();

    std::shared_ptr<int> ranks_bev_ptr = nullptr;
    std::shared_ptr<int> ranks_depth_ptr = nullptr;
    std::shared_ptr<int> ranks_feat_ptr = nullptr;
    std::shared_ptr<int> interval_starts_ptr = nullptr;
    std::shared_ptr<int> interval_lengths_ptr = nullptr;

    
    if (!is_load_input_from_torch) {
        InitViewTransformer(ranks_bev_ptr, ranks_depth_ptr, ranks_feat_ptr, 
                                    interval_starts_ptr, interval_lengths_ptr);
    }
    else
    {
        valid_feat_num = 302255;
        int* ranks_depth_host = new int[valid_feat_num];
        int* ranks_feat_host = new int[valid_feat_num];
        int* ranks_bev_host = new int[valid_feat_num];
        unique_bev_num = 22092;
        int* interval_starts_host_ptr = new int[unique_bev_num];
        int* interval_lengths_host_ptr = new int[unique_bev_num];
        ranks_bev_ptr.reset(ranks_bev_host);
        ranks_depth_ptr.reset(ranks_depth_host);
        ranks_feat_ptr.reset(ranks_feat_host);
        interval_starts_ptr.reset(interval_starts_host_ptr);
        interval_lengths_ptr.reset(interval_lengths_host_ptr);
        ReadPtrTxt(debug_in_from_torch_path+"params_for_lss/ranks_bev.txt", ranks_bev_ptr.get(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path+"params_for_lss/ranks_depth.txt", ranks_depth_ptr.get(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path+"params_for_lss/ranks_feat.txt", ranks_feat_ptr.get(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path+"params_for_lss/interval_starts.txt", interval_starts_ptr.get(), unique_bev_num);
        ReadPtrTxt(debug_in_from_torch_path+"params_for_lss/interval_lengths.txt", interval_lengths_ptr.get(), unique_bev_num);
    }
    
    auto end = high_resolution_clock::now();
    duration<float> t = end - start;
    printf("InitVewTransformer cost time : %.4lf ms\n", t.count() * 1000);

    InitEngine(engine_file); // FIXME
    MallocDeviceMemory();

    img_binding_idx = buffer_map.count("img") ? buffer_map["img"] : buffer_map["images"];
    preprocess_ptr->type_int = int(trt_engine->getBindingDataType(img_binding_idx));
    CHECK_CUDA(cudaStreamCreateWithFlags(&infer_stream, cudaStreamNonBlocking));
    if (pred_occ) {
        occ_voxel_num = static_cast<size_t>(bev_h) * static_cast<size_t>(bev_w) * 16;
        CHECK_CUDA(cudaMalloc((void**)&occ_label_u8_dev, occ_voxel_num * sizeof(uint8_t)));
        CHECK_CUDA(cudaMallocHost((void**)&occ_label_u8_host, occ_voxel_num * sizeof(uint8_t)));
    }

    if(use_adj){
        adj_frame_ptr.reset(new adjFrame(adj_num, 
                                        trt_buffer_sizes[buffer_map["curr_bevfeat"]]));
    }

    // cam_params_host = new float[N_img * cam_params_size];
    
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["ranks_bev"]], ranks_bev_ptr.get(), 
                                        valid_feat_num * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["ranks_depth"]], ranks_depth_ptr.get(), 
                                        valid_feat_num * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["ranks_feat"]], ranks_feat_ptr.get(), 
                                        valid_feat_num * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["interval_starts"]], interval_starts_ptr.get(), 
                                        unique_bev_num * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["interval_lengths"]], interval_lengths_ptr.get(), 
                                        unique_bev_num * sizeof(int), cudaMemcpyHostToDevice));

}



void BEVDet::InitCamParams(const std::vector<Eigen::Quaternion<float>> &curr_cams2ego_rot,
                           const std::vector<Eigen::Translation3f> &curr_cams2ego_trans,
                           const std::vector<Eigen::Matrix3f> &curr_cams_intrin){
    for(int i = 0; i < N_img; i++){
        cam_params_host[i * cam_params_size +  0] = curr_cams_intrin[i](0, 0);
        cam_params_host[i * cam_params_size +  1] = curr_cams_intrin[i](1, 1);
        cam_params_host[i * cam_params_size +  2] = curr_cams_intrin[i](0, 2);
        cam_params_host[i * cam_params_size +  3] = curr_cams_intrin[i](1, 2);
        cam_params_host[i * cam_params_size +  4] = post_rot(0, 0);
        cam_params_host[i * cam_params_size +  5] = post_rot(0, 1);
        cam_params_host[i * cam_params_size +  6] = post_trans.translation()(0);
        cam_params_host[i * cam_params_size +  7] = post_rot(1, 0);
        cam_params_host[i * cam_params_size +  8] = post_rot(1, 1);
        cam_params_host[i * cam_params_size +  9] = post_trans.translation()(1);
        cam_params_host[i * cam_params_size + 10] = 1.f; // bda 0 0
        cam_params_host[i * cam_params_size + 11] = 0.f; // bda 0 1
        cam_params_host[i * cam_params_size + 12] = 0.f; // bda 1 0
        cam_params_host[i * cam_params_size + 13] = 1.f; // bda 1 1
        cam_params_host[i * cam_params_size + 14] = 1.f; // bda 2 2 
        cam_params_host[i * cam_params_size + 15] = curr_cams2ego_rot[i].matrix()(0, 0);
        cam_params_host[i * cam_params_size + 16] = curr_cams2ego_rot[i].matrix()(0, 1);
        cam_params_host[i * cam_params_size + 17] = curr_cams2ego_rot[i].matrix()(0, 2);
        cam_params_host[i * cam_params_size + 18] = curr_cams2ego_trans[i].translation()(0);
        cam_params_host[i * cam_params_size + 19] = curr_cams2ego_rot[i].matrix()(1, 0);
        cam_params_host[i * cam_params_size + 20] = curr_cams2ego_rot[i].matrix()(1, 1);
        cam_params_host[i * cam_params_size + 21] = curr_cams2ego_rot[i].matrix()(1, 2);
        cam_params_host[i * cam_params_size + 22] = curr_cams2ego_trans[i].translation()(1);
        cam_params_host[i * cam_params_size + 23] = curr_cams2ego_rot[i].matrix()(2, 0);
        cam_params_host[i * cam_params_size + 24] = curr_cams2ego_rot[i].matrix()(2, 1);
        cam_params_host[i * cam_params_size + 25] = curr_cams2ego_rot[i].matrix()(2, 2);
        cam_params_host[i * cam_params_size + 26] = curr_cams2ego_trans[i].translation()(2);
        // std::cout << cam_params_host[i * cam_params_size + 0] << " : " << std::endl;
    }

}


void BEVDet::InitParams(const std::string &config_file){
    mean = std::vector<float>(3);
    std = std::vector<float>(3);

    YAML::Node model_config = YAML::LoadFile(config_file);
    N_img = model_config["data_config"]["Ncams"].as<int>();
    src_img_h = model_config["data_config"]["src_size"][0].as<int>();
    src_img_w = model_config["data_config"]["src_size"][1].as<int>();
    input_img_h = model_config["data_config"]["input_size"][0].as<int>();
    input_img_w = model_config["data_config"]["input_size"][1].as<int>();
    crop_h = model_config["data_config"]["crop"][0].as<int>();
    crop_w = model_config["data_config"]["crop"][1].as<int>();
    mean[0] = model_config["mean"][0].as<float>();
    mean[1] = model_config["mean"][1].as<float>();
    mean[2] = model_config["mean"][2].as<float>();
    std[0] = model_config["std"][0].as<float>();
    std[1] = model_config["std"][1].as<float>();
    std[2] = model_config["std"][2].as<float>();
    down_sample = model_config["model"]["down_sample"].as<int>();
    depth_start = model_config["grid_config"]["depth"][0].as<float>();
    depth_end = model_config["grid_config"]["depth"][1].as<float>();
    depth_step = model_config["grid_config"]["depth"][2].as<float>();
    x_start = model_config["grid_config"]["x"][0].as<float>();
    x_end = model_config["grid_config"]["x"][1].as<float>();
    x_step = model_config["grid_config"]["x"][2].as<float>();
    y_start = model_config["grid_config"]["y"][0].as<float>();
    y_end = model_config["grid_config"]["y"][1].as<float>();
    y_step = model_config["grid_config"]["y"][2].as<float>();
    z_start = model_config["grid_config"]["z"][0].as<float>();
    z_end = model_config["grid_config"]["z"][1].as<float>();
    z_step = model_config["grid_config"]["z"][2].as<float>();
    use_adj = model_config["use_adj"].as<bool>();
    pred_det3d = model_config["pred_det3d"].as<bool>();
    pred_occ = model_config["pred_occ"].as<bool>();
    use_depth = model_config["use_depth"].as<bool>();
    if (use_adj){
        bevpool_channel = model_config["model"]["bevpool_channels"].as<int>();
    }
    if (pred_det3d){
        nms_pre_maxnum = model_config["test_cfg"]["max_per_img"].as<int>();
        nms_post_maxnum = model_config["test_cfg"]["post_max_size"].as<int>();
        score_thresh = model_config["test_cfg"]["score_threshold"].as<float>();
        nms_overlap_thresh = model_config["test_cfg"]["nms_thr"][0].as<float>();
        transform_size = model_config["transform_size"].as<int>();
        cam_params_size = model_config["cam_params_size"].as<int>();

        std::vector<std::vector<float>> nms_factor_temp = model_config["test_cfg"]
                                ["nms_rescale_factor"].as<std::vector<std::vector<float>>>();
        nms_rescale_factor.clear();
        for(auto task_factors : nms_factor_temp){
            for(float factor : task_factors){
                nms_rescale_factor.push_back(factor);
            }
        }
        
        std::vector<std::vector<std::string>> class_name_pre_task;
        class_num = 0;
        YAML::Node tasks = model_config["model"]["tasks"];
        class_num_pre_task = std::vector<int>();
        for(auto it : tasks){
            int num = it["num_class"].as<int>();
            class_num_pre_task.push_back(num);
            class_num += num;
            class_name_pre_task.push_back(it["class_names"].as<std::vector<std::string>>());
        }

        YAML::Node common_head_channel = model_config["model"]["common_head"]["channels"];
        YAML::Node common_head_name = model_config["model"]["common_head"]["names"];
        for(size_t i = 0; i< common_head_channel.size(); i++){
            out_num_task_head[common_head_name[i].as<std::string>()] = 
                                                            common_head_channel[i].as<int>();
        }
    }
        
    if (pred_occ){
        std::vector<std::vector<std::string>> occ_class_name_pre_task;
        YAML::Node occ_task = model_config["model"]["occ_task"];
        occ_class_num_pre_task = std::vector<int>();
        int num = model_config["model"]["occ_task"]["occ_num_class"].as<int>();
        occ_class_num_pre_task.push_back(num);
        occ_class_num = num;
        occ_class_name_pre_task.push_back(model_config["model"]["occ_task"]["occ_class_names"].as<std::vector<std::string>>());
    }

    resize_radio = (float)input_img_w / src_img_w;
    feat_h = input_img_h / down_sample;
    feat_w = input_img_w / down_sample;
    depth_num = (depth_end - depth_start) / depth_step;
    xgrid_num = (x_end - x_start) / x_step;
    ygrid_num = (y_end - y_start) / y_step;
    zgrid_num = (z_end - z_start) / z_step;
    bev_h = ygrid_num;
    bev_w = xgrid_num;


    post_rot << resize_radio, 0, 0,
                0, resize_radio, 0,
                0, 0, 1;
    post_trans.translation() << -crop_w, -crop_h, 0;

    adj_num = 0;
    if(use_adj){
        adj_num = model_config["adj_num"].as<int>();
    }

    // for image preprocess(resize and crop)
    float offset_h = model_config["data_config"]["crop"][0].as<float>() / resize_radio; //mParams.crop_h / mParams.resize_radio;
    float offset_w = model_config["data_config"]["crop"][1].as<float>() / resize_radio; //mParams.crop_w / mParams.resize_radio;
    int n_img = model_config["data_config"]["Ncams"].as<int>();
    int src_img_h = model_config["data_config"]["src_size"][0].as<int>();
    int src_img_w = model_config["data_config"]["src_size"][1].as<int>();
    int dst_img_h = model_config["data_config"]["input_size"][0].as<int>();
    int dst_img_w = model_config["data_config"]["input_size"][1].as<int>();
    int type_int = 0;
    float mean_cpu[3] = {model_config["mean"][0].as<float>(), model_config["mean"][1].as<float>(), model_config["mean"][2].as<float>()};
    float std_cpu[3] = {model_config["std"][0].as<float>(), model_config["std"][1].as<float>(), model_config["std"][2].as<float>()};
    preprocess_ptr.reset(new PreprocessGPU(\
        n_img, src_img_h, src_img_w, \
        dst_img_h, dst_img_w, type_int, \
        mean_cpu, std_cpu, \
        offset_h, offset_w, resize_radio \
    ));
    
    if (pred_det3d){
        postprocess_ptr.reset(new PostprocessGPU(class_num, score_thresh, nms_overlap_thresh,
                                            nms_pre_maxnum, nms_post_maxnum, down_sample,
                                            bev_h, bev_w, x_step, y_step, x_start,
                                            y_start, class_num_pre_task, nms_rescale_factor));
    }

    // if (pred_occ){
    //     occ_postprocess_ptr.reset(new OccPostprocessGPU(occ_class_num, score_thresh, 
    //                                                     occ_class_num_pre_task));
    // }

}

void BEVDet::MallocDeviceMemory(){

    trt_buffer_sizes.resize(trt_engine->getNbBindings());
    trt_buffer_dev = (void**)new void*[trt_engine->getNbBindings()];
    for(int i = 0; i < trt_engine->getNbBindings(); i++){
        nvinfer1::Dims32 dim = trt_context->getBindingDimensions(i);
        size_t size = 1;
        for(int j = 0; j < dim.nbDims; j++){
            size *= dim.d[j];
        }
        size *= dataTypeToSize(trt_engine->getBindingDataType(i));
        trt_buffer_sizes[i] = size;
        CHECK_CUDA(cudaMalloc(&trt_buffer_dev[i], size));
        std::cout << i << ", " << size << " : " << std::endl;
        std::cout << "       "  << trt_engine->getBindingName(i) << std::endl;
        std::cout << "       "  << buffer_map[trt_engine->getBindingName(i)] << std::endl;
    }

    std::cout << "img num binding : " << trt_engine->getNbBindings() << std::endl;

    int head_num = 0;
    if (pred_det3d){
        head_num += 6; 
    }
    if (pred_occ){
        head_num += 1; 
    }
    post_buffer = (void**)new void*[head_num];
    // post_buffer = (void**)new void*[head_num+8];  //warning: head_num+6 should be same with the last raw in the cpp 
    int start_ind = 0;
    if (pred_det3d){
        for(size_t i = 0; i < class_num_pre_task.size(); i++){
            post_buffer[i * 6 + 0] = trt_buffer_dev[buffer_map["reg_" + std::to_string(i)]];
            post_buffer[i * 6 + 1] = trt_buffer_dev[buffer_map["height_" + std::to_string(i)]];
            post_buffer[i * 6 + 2] = trt_buffer_dev[buffer_map["dim_" + std::to_string(i)]];
            post_buffer[i * 6 + 3] = trt_buffer_dev[buffer_map["rot_" + std::to_string(i)]];
            post_buffer[i * 6 + 4] = trt_buffer_dev[buffer_map["vel_" + std::to_string(i)]];
            post_buffer[i * 6 + 5] = trt_buffer_dev[buffer_map["heatmap_" + std::to_string(i)]];
        }
        start_ind += 6;
    }
    if (pred_occ){
        for(size_t i = start_ind; i < head_num; i++){
            post_buffer[i] = trt_buffer_dev[buffer_map["cls_occ_label"]];
        }
    }

    // post_buffer[head_num] = trt_buffer_dev[buffer_map["tran_feat"]];
    // post_buffer[head_num+1] = trt_buffer_dev[buffer_map["depth"]];
    // post_buffer[head_num+2] = trt_buffer_dev[buffer_map["lss_feat"]];
    // post_buffer[head_num+3] = trt_buffer_dev[buffer_map["bev_feature_0"]];
    // post_buffer[head_num+4] = trt_buffer_dev[buffer_map["bev_feature_1"]];
    // post_buffer[head_num+5] = trt_buffer_dev[buffer_map["bev_feature_2"]];
    // post_buffer[head_num+6] = trt_buffer_dev[buffer_map["occ_bev_feature"]];
    // post_buffer[head_num+7] = trt_buffer_dev[buffer_map["cls_occ_label"]];

    return;
}


void BEVDet::InitViewTransformer(std::shared_ptr<int> &ranks_bev_ptr, 
                                 std::shared_ptr<int> &ranks_depth_ptr, 
                                 std::shared_ptr<int> &ranks_feat_ptr, 
                                 std::shared_ptr<int> &interval_starts_ptr, 
                                 std::shared_ptr<int> &interval_lengths_ptr){

    int num_points = N_img * depth_num * feat_h * feat_w;
    Eigen::Vector3f* frustum = new Eigen::Vector3f[num_points];

    for(int i = 0; i < N_img; i++){
        for(int d_ = 0; d_ < depth_num; d_++){
            for(int h_ = 0; h_ < feat_h; h_++){
                for(int w_ = 0; w_ < feat_w; w_++){
                    int offset = i * depth_num * feat_h * feat_w + d_ * feat_h * feat_w
                                                                 + h_ * feat_w + w_;
                    (frustum + offset)->x() = (float)w_ * (input_img_w - 1) / (feat_w - 1);
                    (frustum + offset)->y() = (float)h_ * (input_img_h - 1) / (feat_h - 1);
                    (frustum + offset)->z() = (float)d_ * depth_step + depth_start;

                    // eliminate post transformation
                    *(frustum + offset) -= post_trans.translation();
                    *(frustum + offset) = post_rot.inverse() * *(frustum + offset);
                    // 
                    (frustum + offset)->x() *= (frustum + offset)->z();
                    (frustum + offset)->y() *= (frustum + offset)->z();
                    // img to ego -> rot -> trans
                    *(frustum + offset) = cams2ego_rot[i] * cams_intrin[i].inverse()
                                    * *(frustum + offset) + cams2ego_trans[i].translation();

                    // voxelization
                    *(frustum + offset) -= Eigen::Vector3f(x_start, y_start, z_start);
                    (frustum + offset)->x() = (int)((frustum + offset)->x() / x_step);
                    (frustum + offset)->y() = (int)((frustum + offset)->y() / y_step);
                    (frustum + offset)->z() = (int)((frustum + offset)->z() / z_step);
                }
            }
        }
    }

    int* _ranks_depth = new int[num_points];
    int* _ranks_feat = new int[num_points];

    for(int i = 0; i < num_points; i++){
        _ranks_depth[i] = i;
    }
    for(int i = 0; i < N_img; i++){
        for(int d_ = 0; d_ < depth_num; d_++){
            for(int u = 0; u < feat_h * feat_w; u++){
                int offset = i * (depth_num * feat_h * feat_w) + d_ * (feat_h * feat_w) + u;
                _ranks_feat[offset] = i * feat_h * feat_w + u;
            }
        }
    }

    std::vector<int> kept;
    for(int i = 0; i < num_points; i++){
        if((int)(frustum + i)->x() >= 0 && (int)(frustum + i)->x() < xgrid_num &&
           (int)(frustum + i)->y() >= 0 && (int)(frustum + i)->y() < ygrid_num &&
           (int)(frustum + i)->z() >= 0 && (int)(frustum + i)->z() < zgrid_num){
            kept.push_back(i);
        }
    }

    valid_feat_num = kept.size();
    int* ranks_depth_host = new int[valid_feat_num];
    int* ranks_feat_host = new int[valid_feat_num];
    int* ranks_bev_host = new int[valid_feat_num];
    int* order = new int[valid_feat_num];

    for(int i = 0; i < valid_feat_num; i++){
        Eigen::Vector3f &p = frustum[kept[i]];
        ranks_bev_host[i] = (int)p.z() * xgrid_num * ygrid_num + 
                            (int)p.y() * xgrid_num + (int)p.x();
        order[i] = i;
    }

    thrust::sort_by_key(ranks_bev_host, ranks_bev_host + valid_feat_num, order);
    for(int i = 0; i < valid_feat_num; i++){
        ranks_depth_host[i] = _ranks_depth[kept[order[i]]];
        ranks_feat_host[i] = _ranks_feat[kept[order[i]]];
    }

    delete[] _ranks_depth;
    delete[] _ranks_feat;
    delete[] frustum;
    delete[] order;

    std::vector<int> interval_starts_host;
    std::vector<int> interval_lengths_host;

    interval_starts_host.push_back(0);
    int len = 1;
    for(int i = 1; i < valid_feat_num; i++){
        if(ranks_bev_host[i] != ranks_bev_host[i - 1]){
            interval_starts_host.push_back(i);
            interval_lengths_host.push_back(len);
            len=1;
        }
        else{
            len++;
        }
    }
    
    interval_lengths_host.push_back(len);
    unique_bev_num = interval_lengths_host.size();


    int* interval_starts_host_ptr = new int[interval_starts_host.size()];
    int* interval_lengths_host_ptr = new int[interval_lengths_host.size()];

    memcpy(interval_starts_host_ptr, interval_starts_host.data(), 
                                            interval_starts_host.size() * sizeof(int));
    memcpy(interval_lengths_host_ptr, interval_lengths_host.data(), 
                                            interval_lengths_host.size() * sizeof(int));

    ranks_bev_ptr.reset(ranks_bev_host);
    ranks_depth_ptr.reset(ranks_depth_host);
    ranks_feat_ptr.reset(ranks_feat_host);
    interval_starts_ptr.reset(interval_starts_host_ptr);
    interval_lengths_ptr.reset(interval_lengths_host_ptr);

    printf("valid_feat_num: %d \n", valid_feat_num);
    printf("unique_bev_num: %d \n", unique_bev_num);
}


void print_dim(nvinfer1::Dims dim){
    for(auto i = 0; i < dim.nbDims; i++){
        printf("%d%c", dim.d[i], i == dim.nbDims - 1 ? '\n' : ' ');
    }
}

int BEVDet::InitEngine(const std::string &engine_file){

    if(DeserializeTRTEngine(engine_file, &trt_engine)){
        return EXIT_FAILURE;
    }

    if(trt_engine == nullptr){
        std::cerr << "Failed to deserialize engine file!" << std::endl;
        return EXIT_FAILURE;
    }
    trt_context = trt_engine->createExecutionContext();

    if (trt_context == nullptr) {
        std::cerr << "Failed to create TensorRT Execution Context!" << std::endl;
        return EXIT_FAILURE;
    }

    // set bindings
    std::vector<nvinfer1::Dims32> shapes{
        {4, {N_img, 3, input_img_h, input_img_w}},
        {1, {valid_feat_num}},
        {1, {valid_feat_num}},
        {1, {valid_feat_num}},
        {1, {unique_bev_num}},
        {1, {unique_bev_num}}
    };

    for(size_t i = 0; i < shapes.size(); i++){
         trt_context->setBindingDimensions(i, shapes[i]);
    }

    buffer_map.clear();
    for(auto i = 0; i < trt_engine->getNbBindings(); i++){
        auto dim = trt_context->getBindingDimensions(i);
        auto name = trt_engine->getBindingName(i);
        buffer_map[name] = i;
        std::cout << "buffer_map[" << name << "] = " << i << ", ";
        print_dim(dim);
    }
    std::cout << std::endl;

    return EXIT_SUCCESS;
}
void save_tensor(size_t size, const void * ptr, const std::string& file){
    float* tensor = new float[size];
    CHECK_CUDA(cudaMemcpy(tensor, ptr, size * sizeof(float), cudaMemcpyDeviceToHost));
    std::ofstream out(file, std::ios::out | std::ios::binary);
    out.write((char*)tensor, size * sizeof(float));
    out.close();
    delete[] tensor;
}


int BEVDet::DeserializeTRTEngine(const std::string &engine_file, 
                                 nvinfer1::ICudaEngine **engine_ptr){
    int verbosity = static_cast<int>(nvinfer1::ILogger::Severity::kWARNING);
    std::stringstream engine_stream;
    engine_stream.seekg(0, engine_stream.beg);

    std::ifstream file(engine_file);
    engine_stream << file.rdbuf();
    file.close();

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(g_logger);
    if (runtime == nullptr) {
        std::string msg("Failed to build runtime parser!");
        g_logger.log(nvinfer1::ILogger::Severity::kERROR, msg.c_str());
        return EXIT_FAILURE;
    }
    engine_stream.seekg(0, std::ios::end);
    const int engine_size = engine_stream.tellg();

    engine_stream.seekg(0, std::ios::beg); 
    void* engine_str = malloc(engine_size);
    engine_stream.read((char*)engine_str, engine_size);
    
    nvinfer1::ICudaEngine *engine = runtime->deserializeCudaEngine(engine_str, engine_size, NULL);
    if (engine == nullptr) {
        std::string msg("Failed to build engine parser!");
        g_logger.log(nvinfer1::ILogger::Severity::kERROR, msg.c_str());
        return EXIT_FAILURE;
    }
    *engine_ptr = engine;
    for (int bi = 0; bi < engine->getNbBindings(); bi++) {
        if (engine->bindingIsInput(bi) == true){
            printf("Binding %d (%s): Input. \n", bi, engine->getBindingName(bi));
        }
        else{
            printf("Binding %d (%s): Output. \n", bi, engine->getBindingName(bi));
        }
    }
    return EXIT_SUCCESS;
}


void BEVDet::GetAdjBEVFeature(const std::string &curr_scene_token, 
                         const Eigen::Quaternion<float> &ego2global_rot,
                         const Eigen::Translation3f &ego2global_trans) {

    int flag = 1;
    if(adj_frame_ptr->lastScenesToken() != curr_scene_token){
        adj_frame_ptr->reset();
        flag = 0;
    }

    // idx越小, adj_bevfeat越新
    for(int i = 0; i < adj_num; i++){
        const void* adj_buffer = adj_frame_ptr->getFrameBuffer(i);

        size_t buf_size = trt_buffer_sizes[buffer_map["adj_feats"]] / adj_num;

        CHECK_CUDA(cudaMemcpy((char*)trt_buffer_dev[buffer_map["adj_feats"]] + i * buf_size,
                                adj_buffer, buf_size, cudaMemcpyDeviceToDevice));

        Eigen::Quaternion<float> adj_ego2global_rot;
        Eigen::Translation3f adj_ego2global_trans;
        adj_frame_ptr->getEgo2Global(i, adj_ego2global_rot, adj_ego2global_trans);
        
        GetCurr2AdjTransform(ego2global_rot, 
                            adj_ego2global_rot, 
                            ego2global_trans,
                            adj_ego2global_trans, 
                            (float *)trt_buffer_dev[buffer_map["transforms"]] + i * transform_size);
    }
    CHECK_CUDA(cudaMemcpy(trt_buffer_dev[buffer_map["flag"]], &flag, 
                        trt_buffer_sizes[buffer_map["flag"]], cudaMemcpyHostToDevice));

}


void BEVDet::GetCurr2AdjTransform(const Eigen::Quaternion<float> &curr_ego2global_rot,
                                const Eigen::Quaternion<float> &adj_ego2global_rot,
                                const Eigen::Translation3f &curr_ego2global_trans,
                                const Eigen::Translation3f &adj_ego2global_trans,
                                float* transform_dev){
    Eigen::Matrix4f curr_e2g_transform;
    Eigen::Matrix4f adj_e2g_transform;

    for(int i = 0; i < 3; i++){
        for(int j = 0; j < 3; j++){
            curr_e2g_transform(i, j) = curr_ego2global_rot.matrix()(i, j);
            adj_e2g_transform(i, j) = adj_ego2global_rot.matrix()(i, j);
        }
    }
    for(int i = 0; i < 3; i++){
        curr_e2g_transform(i, 3) = curr_ego2global_trans.vector()(i);
        adj_e2g_transform(i, 3) = adj_ego2global_trans.vector()(i);

        curr_e2g_transform(3, i) = 0.f;
        adj_e2g_transform(3, i) = 0.f;
    }
    curr_e2g_transform(3, 3) = 1.f;
    adj_e2g_transform(3, 3) = 1.f;

    Eigen::Matrix4f currEgo2adjEgo = adj_e2g_transform.inverse() * curr_e2g_transform;
    Eigen::Matrix3f currEgo2adjEgo_2d;
    for(int i = 0; i < 2; i++){
        for(int j = 0; j < 2; j++){
            currEgo2adjEgo_2d(i, j) = currEgo2adjEgo(i, j);
        }
    }
    currEgo2adjEgo_2d(2, 0) = 0.f;
    currEgo2adjEgo_2d(2, 1) = 0.f;
    currEgo2adjEgo_2d(2, 2) = 1.f;
    currEgo2adjEgo_2d(0, 2) = currEgo2adjEgo(0, 3);
    currEgo2adjEgo_2d(1, 2) = currEgo2adjEgo(1, 3);

    Eigen::Matrix3f gridbev2egobev;
    gridbev2egobev(0, 0) = x_step;
    gridbev2egobev(1, 1) = y_step;
    gridbev2egobev(0, 2) = x_start;
    gridbev2egobev(1, 2) = y_start;
    gridbev2egobev(2, 2) = 1.f;

    gridbev2egobev(0, 1) = 0.f;
    gridbev2egobev(1, 0) = 0.f;
    gridbev2egobev(2, 0) = 0.f;
    gridbev2egobev(2, 1) = 0.f;

    Eigen::Matrix3f currgrid2adjgrid = gridbev2egobev.inverse() * currEgo2adjEgo_2d * gridbev2egobev;

    CHECK_CUDA(cudaMemcpy(transform_dev, Eigen::Matrix3f(currgrid2adjgrid.transpose()).data(),
                                    transform_size * sizeof(float), cudaMemcpyHostToDevice));

}



int BEVDet::DoInfer(const camsData& cam_data, std::vector<Box> &out_detections, float &cost_time,
                                                                    int idx){

    // uint8_t* img_ori_cpu = (uint8_t*)malloc(6 * 900 * 1600 * 3 * sizeof(uint8_t));
    // CHECK_CUDA(cudaMemcpy(img_ori_cpu, cam_data.imgs_dev, 6 *900 * 1600 * 3 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    // SavePtrTxt(debug_file_save_path + "bevdet_img_int8_by_ori_c++.txt", img_ori_cpu, 6 * 900 * 1600 * 3);
    // std::cout << "img_ori_cpu[0]:" << (float)img_ori_cpu[0] << std::endl;
    // std::cout << "img_ori_cpu[100]:" << (float)img_ori_cpu[100] << std::endl;
    // std::cout << "img_ori_cpu[1000]:" << (float)img_ori_cpu[1000] << std::endl;
    // std::cout << "img_ori_cpu[10000]:" << (float)img_ori_cpu[10000] << std::endl;
    // std::cout << "img_ori_cpu[20000]:" << (float)img_ori_cpu[20000] << std::endl;

    printf("%d, scenes_token : %s, timestamp : %lld\n", idx + 1, cam_data.param.scene_token.data(), 
                                cam_data.param.timestamp);

    auto pre_start = high_resolution_clock::now();
    if (is_load_input_from_torch) {
        int img_size_num = N_img * input_img_h * input_img_w * 3;
        float* img_processed_host = new float[img_size_num];
        ReadPtrTxt(debug_in_from_torch_path+"torch_out_for_c_debug_0/torch_img.txt", img_processed_host, img_size_num);
        if (trt_engine->getBindingDataType(img_binding_idx) == nvinfer1::DataType::kHALF) {
            std::vector<uint16_t> fp16_buf(img_size_num);
            for (int i = 0; i < img_size_num; ++i) {
                __half h = __float2half(img_processed_host[i]);
                memcpy(&fp16_buf[i], &h, sizeof(uint16_t));
            }
            CHECK_CUDA(cudaMemcpyAsync(trt_buffer_dev[img_binding_idx], fp16_buf.data(),
                                       img_size_num * sizeof(uint16_t), cudaMemcpyHostToDevice, infer_stream));
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        } else {
            CHECK_CUDA(cudaMemcpyAsync(trt_buffer_dev[img_binding_idx], img_processed_host,
                                       img_size_num * sizeof(float), cudaMemcpyHostToDevice, infer_stream));
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        }
        delete[] img_processed_host;
    } else {
        // Zero-copy GPU preprocess directly into TensorRT input buffer (FP16 or FP32)
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffer_dev[img_binding_idx], infer_stream);
    }
    auto start = high_resolution_clock::now();

    if (use_adj) {
        GetAdjBEVFeature(cam_data.param.scene_token, 
                        cam_data.param.ego2global_rot, 
                        cam_data.param.ego2global_trans);
    }

    if (pred_occ && !use_adj) {
        if (!graph_captured) {
            // Warmup once on stream before graph capture to ensure lazy TRT state is initialized
            if (!trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr)) {
                printf("BEVDet forward failing!\n");
            }
            pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev,
                                       occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, infer_stream));
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));

            CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeGlobal));
            trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
            pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev,
                                       occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, infer_stream));
            CHECK_CUDA(cudaStreamEndCapture(infer_stream, &infer_graph));
            CHECK_CUDA(cudaGraphInstantiate(&infer_graph_exec, infer_graph, NULL, NULL, 0));
            graph_captured = true;
        } else {
            CHECK_CUDA(cudaGraphLaunch(infer_graph_exec, infer_stream));
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        }
    } else {
        if (!trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr)) {
            printf("BEVDet forward failing!\n");
        }
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }

    if (use_adj) {
        adj_frame_ptr->saveFrameBuffer(trt_buffer_dev[buffer_map["curr_bevfeat"]],
                                        cam_data.param.scene_token, 
                                        cam_data.param.ego2global_rot, 
                                        cam_data.param.ego2global_trans);
    }
    auto end = high_resolution_clock::now();

    if (pred_det3d) {
        postprocess_ptr->DoPostprocess(post_buffer, out_detections);
    }
    
    if (is_result_save && pred_occ) {
        std::cout << "===============================occ label===============================" << std::endl;
        SavePtrTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt", occ_label_u8_host, (int)occ_voxel_num);
    }

    auto post_end = high_resolution_clock::now();

    duration<double> pre_t = start - pre_start;
    duration<double> infer_t = post_end - pre_start;
    duration<double> engine_t = end - start;
    duration<double> post_t = post_end - end;

    cost_time = infer_t.count() * 1000;
    printf("Preprocess  : %.5lf ms\n", pre_t.count() * 1000);
    printf("TRT-Engine  : %.5lf ms\n", engine_t.count() * 1000);
    printf("Postprocess : %.5lf ms\n", post_t.count() * 1000);
    printf("Inference   : %.5lf ms\n", infer_t.count() * 1000);

    return EXIT_SUCCESS;
}


BEVDet::~BEVDet(){
    for (int s = 0; s < 2; ++s) {
        if (slot_graph_exec[s]) cudaGraphExecDestroy(slot_graph_exec[s]);
        if (slot_graph[s]) cudaGraphDestroy(slot_graph[s]);
    }
    if (infer_graph_exec) cudaGraphExecDestroy(infer_graph_exec);
    if (infer_graph) cudaGraphDestroy(infer_graph);
    if (occ_label_u8_host) CHECK_CUDA(cudaFreeHost(occ_label_u8_host));
    if (occ_label_u8_dev) CHECK_CUDA(cudaFree(occ_label_u8_dev));
    if (infer_stream) CHECK_CUDA(cudaStreamDestroy(infer_stream));

    for(int i = 0; i < trt_engine->getNbBindings(); i++){
        CHECK_CUDA(cudaFree(trt_buffer_dev[i]));
    }
    delete[] trt_buffer_dev;
    delete[] post_buffer;

    delete[] cam_params_host;

    trt_context->destroy();
    trt_engine->destroy();
}

namespace {
struct DummyProfiler : public nvinfer1::IProfiler {
    void reportLayerTime(const char*, float) noexcept override {}
};

struct LayerProfiler : public nvinfer1::IProfiler {
    struct Entry {
        float total_ms;
        int count;
    };
    std::map<std::string, Entry> records;
    std::vector<std::string> order;
    bool enabled = false;

    void reportLayerTime(const char* layerName, float ms) noexcept override {
        if (!enabled) return;
        auto it = records.find(layerName);
        if (it == records.end()) {
            order.push_back(layerName);
            Entry e; e.total_ms = ms; e.count = 1;
            records[layerName] = e;
        } else {
            it->second.total_ms += ms;
            it->second.count += 1;
        }
    }
};
} // namespace

void BEVDet::Benchmark(const camsData &cam_data, int warmup, int iters, bool dump_layers) {
    cudaEvent_t e0, e1, e2, e3, e4;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    CHECK_CUDA(cudaEventCreate(&e3));
    CHECK_CUDA(cudaEventCreate(&e4));

    int img_idx = img_binding_idx;
    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);

    // 1) Warmup async enqueueV2 path
    for (int i = 0; i < warmup; ++i) {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffer_dev[img_idx], infer_stream);
        trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
        pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_pre(iters), t_trt(iters), t_pack(iters), t_d2h(iters), t_total(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffer_dev[img_idx], infer_stream);
        CHECK_CUDA(cudaEventRecord(e1, infer_stream));
        trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
        CHECK_CUDA(cudaEventRecord(e2, infer_stream));
        pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
        CHECK_CUDA(cudaEventRecord(e3, infer_stream));
        CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));

        CHECK_CUDA(cudaEventElapsedTime(&t_pre[i], e0, e1));
        CHECK_CUDA(cudaEventElapsedTime(&t_trt[i], e1, e2));
        CHECK_CUDA(cudaEventElapsedTime(&t_pack[i], e2, e3));
        CHECK_CUDA(cudaEventElapsedTime(&t_d2h[i], e3, e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_total[i], e0, e4));
    }

    // 2) Capture & benchmark full GPU pipeline as CUDA Graph (Preprocess + TRT + Pack + Pinned D2H)
    cudaGraph_t full_graph = nullptr;
    cudaGraphExec_t full_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeGlobal));
    preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffer_dev[img_idx], infer_stream);
    trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
    pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
    CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    CHECK_CUDA(cudaStreamEndCapture(infer_stream, &full_graph));
    CHECK_CUDA(cudaGraphInstantiate(&full_exec, full_graph, NULL, NULL, 0));

    for (int i = 0; i < 10; ++i) {
        CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_graph(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_graph[i], e0, e4));
    }
    CHECK_CUDA(cudaGraphExecDestroy(full_exec));
    CHECK_CUDA(cudaGraphDestroy(full_graph));

    auto stats = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        double sum = 0.0;
        for (float x : v) sum += x;
        struct S { double mean, minv, p50, p95; };
        return S{sum / v.size(), v.front(), v[v.size() / 2], v[size_t(v.size() * 0.95)]};
    };

    auto s_pre = stats(t_pre);
    auto s_trt = stats(t_trt);
    auto s_pack = stats(t_pack);
    auto s_d2h = stats(t_d2h);
    auto s_tot = stats(t_total);
    auto s_grp = stats(t_graph);

    printf("\n================ Benchmark (%d warmup, %d iters) ================\n", warmup, iters);
    printf("[BENCH] Img Binding Type         : %s (%zu bytes)\n",
           dataTypeToString(trt_engine->getBindingDataType(img_idx)).c_str(), trt_buffer_sizes[img_idx]);
    printf("[BENCH] Preprocess (zero-copy)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_pre.mean, s_pre.minv, s_pre.p50, s_pre.p95);
    printf("[BENCH] TRT Engine (enqueueV2)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_trt.mean, s_trt.minv, s_trt.p50, s_trt.p95);
    printf("[BENCH] Postprocess Pack (u8)    : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_pack.mean, s_pack.minv, s_pack.p50, s_pack.p95);
    printf("[BENCH] Postprocess D2H (0.64MB) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_d2h.mean, s_d2h.minv, s_d2h.p50, s_d2h.p95);
    printf("[BENCH] GPU Pipeline (enqueueV2) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_tot.mean, s_tot.minv, s_tot.p50, s_tot.p95, 1000.0 / s_tot.mean);
    printf("[BENCH] GPU Pipeline (CUDA Graph): mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_grp.mean, s_grp.minv, s_grp.p50, s_grp.p95, 1000.0 / s_grp.mean);

    // Save result for accuracy verification
    if (is_result_save && pred_occ) {
        auto s0 = high_resolution_clock::now();
        SavePtrTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt", occ_label_u8_host, (int)occ_voxel_num);
        auto s1 = high_resolution_clock::now();
        printf("[BENCH] SavePtrTxt (640k lines)  : %.3f ms\n", duration<double, std::milli>(s1 - s0).count());
    }

    if (dump_layers) {
        nvinfer1::IEngineInspector* inspector = trt_engine->createEngineInspector();
        if (inspector) {
            inspector->setExecutionContext(trt_context);
            printf("\n----------- Sample Layer Inspector Info -----------\n");
            int nb = trt_engine->getNbLayers();
            for (int l = 0; l < nb; ++l) {
                const char* info = inspector->getLayerInformation(l, nvinfer1::LayerInformationFormat::kONELINE);
                std::string s(info ? info : "");
                if (l < 4 || s.find("bev_pool") != std::string::npos || s.find("Conv_191") != std::string::npos || s.find("Conv_185") != std::string::npos || s.find("MatMul_209") != std::string::npos || s.find("ArgMax") != std::string::npos) {
                    printf("  L%03d: %s\n", l, s.c_str());
                }
            }
            delete inspector;
        }
        LayerProfiler profiler;
        trt_context->setProfiler(&profiler);
        profiler.enabled = true;
        const int prof_iters = 20;
        for (int i = 0; i < prof_iters; ++i) {
            trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
        }
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        profiler.enabled = false;
        static DummyProfiler dummy;
        trt_context->setProfiler(&dummy);

        std::vector<std::pair<float, std::string>> sorted_layers;
        float sum_layers = 0.f;
        float sum_reformat = 0.f, sum_bevpool = 0.f, sum_conv = 0.f, sum_argmax_head = 0.f, sum_other = 0.f;
        for (const auto& name : profiler.order) {
            const auto& e = profiler.records[name];
            float avg = e.total_ms / e.count;
            sum_layers += avg;
            sorted_layers.push_back({avg, name});
            if (name.find("bev_pool") != std::string::npos || name.find("BEVPool") != std::string::npos) {
                sum_bevpool += avg;
            } else if (name.find("Reformatting") != std::string::npos || name.find("reformat") != std::string::npos || name.find("ForeignNode") != std::string::npos) {
                sum_reformat += avg;
            } else if (name.find("ArgMax") != std::string::npos || name.find("occ_head") != std::string::npos || name.find("MatMul") != std::string::npos || name.find("Reshape") != std::string::npos) {
                sum_argmax_head += avg;
            } else if (name.find("Conv") != std::string::npos || name.find("conv") != std::string::npos || name.find("Cask") != std::string::npos) {
                sum_conv += avg;
            } else {
                sum_other += avg;
            }
        }
        std::sort(sorted_layers.begin(), sorted_layers.end(),
                  [](const std::pair<float, std::string>& a, const std::pair<float, std::string>& b) {
                      return a.first > b.first;
                  });

        printf("\n----------- TRT Layer Profile (avg over %d iters, sum=%.3f ms) -----------\n", prof_iters, sum_layers);
        printf("  Summary: Conv=%.3f ms (%.1f%%) | BEVPoolV2=%.3f ms (%.1f%%) | Reformat=%.3f ms (%.1f%%) | Head/ArgMax=%.3f ms (%.1f%%) | Other=%.3f ms (%.1f%%)\n",
               sum_conv, sum_conv / sum_layers * 100.f,
               sum_bevpool, sum_bevpool / sum_layers * 100.f,
               sum_reformat, sum_reformat / sum_layers * 100.f,
               sum_argmax_head, sum_argmax_head / sum_layers * 100.f,
               sum_other, sum_other / sum_layers * 100.f);
        printf("  Top 20 Slowest Layers:\n");
        for (size_t i = 0; i < std::min<size_t>(20, sorted_layers.size()); ++i) {
            printf("    %2zu. %6.3f ms (%5.1f%%)  %s\n",
                   i + 1, sorted_layers[i].first, sorted_layers[i].first / sum_layers * 100.f,
                   sorted_layers[i].second.c_str());
        }
        printf("===================================================================\n\n");
    }

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaEventDestroy(e2));
    CHECK_CUDA(cudaEventDestroy(e3));
    CHECK_CUDA(cudaEventDestroy(e4));
}

int BEVDet::GetSafeCropTop() const {
    if (!preprocess_ptr || preprocess_ptr->offset_h <= 0.0f) return 0;
    // Align downward to 16-row JPEG MCU boundary so both libjpeg_skip_scanlines and nvjpeg ROI
    // stay fast and 100% cover the minimum sampled row roundf(offset_h).
    int raw_top = static_cast<int>(std::floor(preprocess_ptr->offset_h));
    int aligned = (raw_top / 16) * 16;
    return (aligned > 0 && aligned < src_img_h) ? aligned : 0;
}

void BEVDet::PrepareSlotGraph(int slot, const uchar* imgs_dev, uint8_t* occ_u8_host, int src_y_offset) {
    assert(slot == 0 || slot == 1);
    if (slot_graph_exec[slot]) {
        CHECK_CUDA(cudaGraphExecDestroy(slot_graph_exec[slot]));
        slot_graph_exec[slot] = nullptr;
    }
    if (slot_graph[slot]) {
        CHECK_CUDA(cudaGraphDestroy(slot_graph[slot]));
        slot_graph[slot] = nullptr;
    }

    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);
    // Warmup once on stream so TRT lazy initialization finishes prior to graph capture
    preprocess_ptr->DoPreprocess(imgs_dev, trt_buffer_dev[img_binding_idx], infer_stream, src_y_offset);
    trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
    pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
    CHECK_CUDA(cudaMemcpyAsync(occ_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeGlobal));
    preprocess_ptr->DoPreprocess(imgs_dev, trt_buffer_dev[img_binding_idx], infer_stream, src_y_offset);
    trt_context->enqueueV2(trt_buffer_dev, infer_stream, nullptr);
    pack_int32_to_uint8((const int*)post_buffer[0], occ_label_u8_dev, (int)occ_voxel_num, infer_stream);
    CHECK_CUDA(cudaMemcpyAsync(occ_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    CHECK_CUDA(cudaStreamEndCapture(infer_stream, &slot_graph[slot]));
    CHECK_CUDA(cudaGraphInstantiate(&slot_graph_exec[slot], slot_graph[slot], NULL, NULL, 0));
    slot_graph_ready[slot] = true;
}

void BEVDet::LaunchSlotAsync(int slot, cudaEvent_t done_event) {
    assert((slot == 0 || slot == 1) && slot_graph_ready[slot]);
    CHECK_CUDA(cudaGraphLaunch(slot_graph_exec[slot], infer_stream));
    if (done_event) {
        CHECK_CUDA(cudaEventRecord(done_event, infer_stream));
    }
    // Force WDDM / CUDA driver to flush the command buffer immediately to GPU hardware
    // so back-to-back lookahead Graph launches execute without waiting for a later sync call.
    cudaError_t q = cudaStreamQuery(infer_stream);
    if (q != cudaSuccess && q != cudaErrorNotReady) {
        CHECK_CUDA(q);
    }
}

void BEVDet::SyncInferStream() {
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));
}

void BEVDet::SaveOccLabel(const uint8_t* occ_u8_host) {
    if (is_result_save && pred_occ && occ_u8_host) {
        SavePtrTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt",
                   const_cast<uint8_t*>(occ_u8_host), (int)occ_voxel_num);
    }
}