//
// Created by ZhangQuan on 2024/4/22.
//

#ifndef IMAGEDISCRIMINATION_INCEPTION_SIAMESE_H
#define IMAGEDISCRIMINATION_INCEPTION_SIAMESE_H

#include <opencv2/opencv.hpp>

#include "inference.h"

using namespace std;

class InceptionSiamese
{
public:
    InceptionSiamese(int device, const std::string &engine_file);
    ~InceptionSiamese();

    bool infer(const cv::Mat &img, const cv::Mat &ref_img, std::vector<float> &result);

private:
    InferenceEngine *inference_engine_;

    int IMAGE_H{};
    int IMAGE_W{};

    int BATCH_SIZE;
    int INPUT_H;
    int INPUT_W;

    bool preprocess(const cv::Mat &img_ori, cv::Mat &img_resized);
    bool postprocess(const cv::Mat &img, std::vector<float> &result);

    float *input;
    float *output;

#ifdef DEBUG_MODE
    string statistics_time;
#endif
};

#endif //IMAGEDISCRIMINATION_INCEPTION_SIAMESE_H
