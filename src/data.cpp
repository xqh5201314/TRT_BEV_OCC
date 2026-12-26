#include <cstdio>
#include <cstdlib>

#include <chrono>
#include <fstream>
#include <iostream>

#include "cpu_jpegdecoder.h"
#include "data.h"
#include "status.h"

camParams::camParams(const YAML::Node &config, int n, std::vector<std::string> &cams_name)
    : N_img(n) {
    if (static_cast<size_t>(n) != cams_name.size()) {
        TRT_LOG_ERROR("DataLoader", "Need %d camera params, but given %zu camera names", n, cams_name.size());
    }
    ego2global_rot = fromYamlQuater(config["ego2global_rotation"]);
    ego2global_trans = fromYamlTrans(config["ego2global_translation"]);

    lidar2ego_rot = fromYamlQuater(config["lidar2ego_rotation"]);
    lidar2ego_trans = fromYamlTrans(config["lidar2ego_translation"]);

    timestamp = config["timestamp"].as<unsigned long long>();
    scene_token = config["scene_token"].as<std::string>();

    imgs_file.clear();
    cams_intrin.clear();
    cams2ego_rot.clear();
    cams2ego_trans.clear();

    for (const std::string &name : cams_name) {
        imgs_file.push_back(config["cams"][name]["data_path"].as<std::string>());
        cams_intrin.push_back(fromYamlMatrix3f(config["cams"][name]["cam_intrinsic"]));
        cams2ego_rot.push_back(fromYamlQuater(config["cams"][name]["sensor2ego_rotation"]));
        cams2ego_trans.push_back(fromYamlTrans(config["cams"][name]["sensor2ego_translation"]));
    }
}

DataLoader::DataLoader(int _n_img,
                       int _h,
                       int _w,
                       const std::string &_data_infos_path,
                       const std::vector<std::string> &_cams_name,
                       bool _sep)
    : data_infos_path(_data_infos_path),
      cams_name(_cams_name),
      n_img(_n_img),
      img_h(_h),
      img_w(_w),
      cams_intrin(_n_img),
      cams2ego_rot(_n_img),
      cams2ego_trans(_n_img),
#ifdef __HAVE_NVJPEG__
      nvdecoder(_n_img, DECODE_BGR),
#endif
      separate(_sep) {
    YAML::Node temp_seq = YAML::LoadFile(data_infos_path + "/time_sequence.yaml");
    time_sequence = temp_seq["time_sequence"].as<std::vector<int>>();
    sample_num = static_cast<int>(time_sequence.size());

    cams_param.resize(sample_num);

    if (!separate) {
        YAML::Node infos = YAML::LoadFile(data_infos_path + "/samples_info.yaml");

        for (size_t i = 0; i < cams_name.size(); i++) {
            cams_intrin[i] = fromYamlMatrix3f(infos[0]["cams"][cams_name[i]]["cam_intrinsic"]);
            cams2ego_rot[i] = fromYamlQuater(infos[0]["cams"][cams_name[i]]["sensor2ego_rotation"]);
            cams2ego_trans[i] = fromYamlTrans(infos[0]["cams"][cams_name[i]]["sensor2ego_translation"]);
        }
        lidar2ego_rot = fromYamlQuater(infos[0]["lidar2ego_rotation"]);
        lidar2ego_trans = fromYamlTrans(infos[0]["lidar2ego_translation"]);

        for (int i = 0; i < sample_num; i++) {
            cams_param[i] = camParams(infos[i], n_img, cams_name);
        }
    } else {
        YAML::Node config0 = YAML::LoadFile(data_infos_path + "/samples_info/sample0000.yaml");

        for (size_t i = 0; i < cams_name.size(); i++) {
            cams_intrin[i] = fromYamlMatrix3f(config0["cams"][cams_name[i]]["cam_intrinsic"]);
            cams2ego_rot[i] = fromYamlQuater(config0["cams"][cams_name[i]]["sensor2ego_rotation"]);
            cams2ego_trans[i] = fromYamlTrans(config0["cams"][cams_name[i]]["sensor2ego_translation"]);
        }
        lidar2ego_rot = fromYamlQuater(config0["lidar2ego_rotation"]);
        lidar2ego_trans = fromYamlTrans(config0["lidar2ego_translation"]);
    }

    size_t img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(img_h) * static_cast<size_t>(img_w) * 3 * sizeof(uchar);
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&imgs_dev), img_bytes));
    CHECK_CUDA(cudaMemset(imgs_dev, 0, img_bytes));
}

const camsData& DataLoader::data(int idx, bool time_order) {
    if (time_order) {
        if (idx < 0 || idx >= static_cast<int>(time_sequence.size())) {
            TRT_LOG_ERROR("DataLoader", "Index %d out of range [0, %zu)", idx, time_sequence.size());
            cams_data.imgs_dev = imgs_dev;
            return cams_data;
        }
        idx = time_sequence[idx];
    }
    if (!separate) {
        if (idx >= 0 && idx < static_cast<int>(cams_param.size())) {
            cams_data.param = cams_param[idx];
        }
    } else {
        char str_idx[64];
        std::snprintf(str_idx, sizeof(str_idx), "/samples_info/sample%04d.yaml", idx);
        YAML::Node config_idx = YAML::LoadFile(data_infos_path + str_idx);
        cams_data.param = camParams(config_idx, n_img, cams_name);
    }

    imgs_data.clear();
    size_t img_bytes = static_cast<size_t>(n_img) * static_cast<size_t>(img_h) * static_cast<size_t>(img_w) * 3 * sizeof(uchar);
    if (read_sample(cams_data.param.imgs_file, imgs_data) != EXIT_SUCCESS) {
        TRT_LOG_ERROR("DataLoader", "Failed reading sample %d images; zero-filling frame buffer", idx);
        if (imgs_dev) cudaMemset(imgs_dev, 0, img_bytes);
        cams_data.imgs_dev = imgs_dev;
        return cams_data;
    }
#ifdef __HAVE_NVJPEG__
    if (nvdecoder.decode(imgs_data, imgs_dev) != EXIT_SUCCESS) {
        TRT_LOG_WARN("DataLoader", "nvJPEG decode failed on sample %d; falling back to CPU decoder", idx);
        decode_cpu(imgs_data, imgs_dev, img_w, img_h);
    }
#else
    decode_cpu(imgs_data, imgs_dev, img_w, img_h);
#endif
    cams_data.imgs_dev = imgs_dev;
    return cams_data;
}

DataLoader::~DataLoader() {
    if (imgs_dev) {
        cudaFree(imgs_dev);
        imgs_dev = nullptr;
    }
}

int read_image(std::string &image_names, std::vector<char> &raw_data) {
    std::ifstream input(image_names.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
    if (!input.is_open()) {
        TRT_LOG_ERROR("DataLoader", "Cannot open image: %s", image_names.c_str());
        return EXIT_FAILURE;
    }

    std::streamsize file_size = input.tellg();
    if (file_size <= 0) {
        TRT_LOG_ERROR("DataLoader", "Empty image file: %s", image_names.c_str());
        return EXIT_FAILURE;
    }
    input.seekg(0, std::ios::beg);
    raw_data.resize(static_cast<size_t>(file_size));
    if (!input.read(raw_data.data(), file_size)) {
        TRT_LOG_ERROR("DataLoader", "Cannot read from file: %s", image_names.c_str());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int read_sample(std::vector<std::string> &imgs_file, std::vector<std::vector<char>> &imgs_data) {
    imgs_data.resize(imgs_file.size());
    for (size_t i = 0; i < imgs_data.size(); i++) {
        if (read_image(imgs_file[i], imgs_data[i]) != EXIT_SUCCESS) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

Eigen::Translation3f fromYamlTrans(YAML::Node x) {
    std::vector<float> trans = x.as<std::vector<float>>();
    if (trans.size() < 3) return Eigen::Translation3f(0.f, 0.f, 0.f);
    return Eigen::Translation3f(trans[0], trans[1], trans[2]);
}

Eigen::Quaternion<float> fromYamlQuater(YAML::Node x) {
    std::vector<float> quater = x.as<std::vector<float>>();
    if (quater.size() < 4) return Eigen::Quaternion<float>::Identity();
    Eigen::Quaternion<float> q(quater[0], quater[1], quater[2], quater[3]);
    if (q.norm() > 1e-6f) q.normalize();
    return q;
}

Eigen::Matrix3f fromYamlMatrix3f(YAML::Node x) {
    std::vector<std::vector<float>> m = x.as<std::vector<std::vector<float>>>();
    Eigen::Matrix3f mat = Eigen::Matrix3f::Identity();
    for (size_t i = 0; i < std::min<size_t>(3, m.size()); i++) {
        for (size_t j = 0; j < std::min<size_t>(3, m[i].size()); j++) {
            mat(i, j) = m[i][j];
        }
    }
    return mat;
}
