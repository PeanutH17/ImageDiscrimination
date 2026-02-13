//
// Created by Zhangquan on 2024/4/22.
//
#include <algorithm>

#include "inception_siamese.h"

InceptionSiamese::InceptionSiamese(int device, const string &engine_file)
{
    inference_engine_ = new InferenceEngine(device, engine_file);

    BATCH_SIZE = inference_engine_->IO_VEC[0][0];
    INPUT_H = inference_engine_->IO_VEC[0][2];
    INPUT_W = inference_engine_->IO_VEC[0][3];

    input = new float[BATCH_SIZE * 6 * INPUT_H * INPUT_W];

    output = new float[BATCH_SIZE *
                       inference_engine_->IO_VEC[1][1] *
                       inference_engine_->IO_VEC[1][2] *
                       inference_engine_->IO_VEC[1][3]];
}

InceptionSiamese::~InceptionSiamese()
{
    delete inference_engine_;
    inference_engine_ = nullptr;

    delete[] input;
    delete[] output;
}

bool InceptionSiamese::infer(const cv::Mat &img, const cv::Mat &ref_img, std::vector<float> &result)
{
    result.clear();

    this->IMAGE_H = img.rows;
    this->IMAGE_W = img.cols;

#ifdef DEBUG_MODE
    auto start = chrono::system_clock::now();
    statistics_time = "";
#endif

    cv::Mat img_preprocess, img_ref_preprocess;
    preprocess(img, img_preprocess);
    preprocess(ref_img, img_ref_preprocess);

    std::vector<cv::Mat> test_channels;
    split(img_preprocess, test_channels);

    std::vector<cv::Mat> normal_channels;
    split(img_ref_preprocess, normal_channels);

    cv::Mat concatenated_img;

    // 合并通道
    std::vector<cv::Mat> all_channels;
    for (const auto & test_channel : test_channels)
    {
        all_channels.push_back(test_channel);
    }
    for (const auto & normal_channel : normal_channels)
    {
        all_channels.push_back(normal_channel);
    }
    merge(all_channels, concatenated_img);

#ifdef DEBUG_MODE
    auto end = chrono::system_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    statistics_time += "[SEG MODEL] Pre-Process time: " + std::to_string(duration.count()) + "ms";
#endif

    postprocess(concatenated_img, result);

    return true;
}

bool InceptionSiamese::preprocess(const cv::Mat &img_ori, cv::Mat &img_resized)
{
    cv::resize(img_ori, img_resized, cv::Size(this->INPUT_W, this->INPUT_H));
    return true;
}

bool InceptionSiamese::postprocess(const cv::Mat &img, std::vector<float> &result)
{
#ifdef DEBUG_MODE
    auto start = chrono::system_clock::now();
#endif

    for (int y = 0; y < img.rows; ++y)
    {
        for (int x = 0; x < img.cols; ++x)
        {
            const auto* pixel_ptr = img.ptr<uchar>(y, x);
            for (int c = 0; c < img.channels(); ++c)
            {
                int index = c * img.rows * img.cols + y * img.cols + x;
                input[index] = static_cast<float>(pixel_ptr[c] / 255.0);
            }
        }
    }

#ifdef DEBUG_MODE
    auto end = chrono::system_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    statistics_time += "; Data-Copy time: " + std::to_string(duration.count()) + "ms";
    start = chrono::system_clock::now();
#endif

    this->inference_engine_->engine_inference(input, output);

#ifdef DEBUG_MODE
    end = chrono::system_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    statistics_time += "; Model-Infer time: " + std::to_string(duration.count()) + "ms";
    start = chrono::system_clock::now();
#endif

    int grid_size = inference_engine_->IO_VEC[1][2] * inference_engine_->IO_VEC[1][3];
    int output_size = BATCH_SIZE * inference_engine_->IO_VEC[1][1] * grid_size;

    float arr_cls[grid_size];
    float arr_reg[(inference_engine_->IO_VEC[1][1] - 1) * grid_size];

    float score = -999.0;
    int grid_idx = -1;
    for (int i = grid_size; i < output_size; ++i) arr_reg[i - grid_size] = output[i];
    for (int i = 0; i < grid_size; ++i)
    {
        arr_cls[i] = output[i];
        if (output[i] > score)
        {
            score = output[i];
            grid_idx = i;
        }
    }

    auto grid_w = float(inference_engine_->IO_VEC[1][3]);
    int grid_x = int(grid_idx % inference_engine_->IO_VEC[1][3]);
    int grid_y = int(grid_idx / inference_engine_->IO_VEC[1][3]);
    float box_cx = (arr_reg[grid_idx] + float(grid_x)) / grid_w;
    float box_cy = (arr_reg[grid_idx + grid_size] + float(grid_y)) / grid_w;
    float box_hw = arr_reg[grid_idx + grid_size * 2] * arr_reg[grid_idx + grid_size * 2];
    float box_hh = arr_reg[grid_idx + grid_size * 3] * arr_reg[grid_idx + grid_size * 3];

    auto box_x1 = float(box_cx - box_hw / 2.0);
    auto box_y1 = float(box_cy - box_hh / 2.0);
    float box_x2 = box_x1 + box_hw;
    float box_y2 = box_y1 + box_hh;
    float x0 = clamp(box_x1 * float(IMAGE_W), 0.f, float(IMAGE_W-1));
    float y0 = clamp(box_y1 * float(IMAGE_H), 0.f, float(IMAGE_H-1));
    float x1 = clamp(box_x2 * float(IMAGE_W), 0.f, float(IMAGE_W-1));
    float y1 = clamp(box_y2 * float(IMAGE_H), 0.f, float(IMAGE_H-1));

    result.push_back(score);
    result.push_back(x0);
    result.push_back(y0);
    result.push_back(x1);
    result.push_back(y1);

#ifdef DEBUG_MODE
    end = chrono::system_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    statistics_time += "; Post-Process time: " + std::to_string(duration.count()) + "ms";
    cout << statistics_time << endl;
#endif

    return true;
}
