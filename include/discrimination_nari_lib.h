//
// Created by ZhangQuan on 2024/4/30.
//

#ifndef IMAGEDISCRIMINATION_DISCRIMINATION_NARI_LIB_H
#define IMAGEDISCRIMINATION_DISCRIMINATION_NARI_LIB_H

#include <string>
#include <jsoncpp/json/json.h>
#include "opencv2/opencv.hpp"

#include "cv_method.h"

using namespace std;

class Discrimination_NARI_LIB
{
public:
    Discrimination_NARI_LIB() = default;
    ~Discrimination_NARI_LIB() = default;
    bool JD_Init(const string &cfg_path="");
    bool JD_Delete();
    bool JD_DoAnalyse(const string &img_path, const string &ref_img_path, int &error_code,
                      string &result_json, const string &xml_path = "", const string &pos_string = "");
    bool JD_DoAnalyse(const cv::Mat &img_mat, const cv::Mat &ref_img_mat, int &error_code,
                      string &result_json, const string &xml_path = "", const string &pos_string = "");
private:
    Discrimination_OPENCV *discriminator;
};

#endif //IMAGEDISCRIMINATION_DISCRIMINATION_NARI_LIB_H
