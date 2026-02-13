//
// Created by ZhangQuan on 2024/4/30.
//

#ifndef IMAGEDISCRIMINATION_CV_METHOD_H
#define IMAGEDISCRIMINATION_CV_METHOD_H

#include "opencv2/opencv.hpp"

using namespace std;

class Discrimination_OPENCV
{
public:
    Discrimination_OPENCV() = default;
    ~Discrimination_OPENCV() = default;
    bool process(const cv::Mat &img_mat, const cv::Mat &ref_img_mat,
                 int &error_code, vector<vector<int>> &result_vec);
};

#endif //IMAGEDISCRIMINATION_CV_METHOD_H
