//
// Created by ZhangQuan on 2024/4/30.
//

#include "discrimination_nari_lib.h"


bool Discrimination_NARI_LIB::JD_Init(const string &cfg_path)
{
    discriminator = new Discrimination_OPENCV();
    return true;
}

bool Discrimination_NARI_LIB::JD_Delete()
{
    delete discriminator;
    discriminator = nullptr;
    return true;
}

bool Discrimination_NARI_LIB::JD_DoAnalyse(const string &img_path, const string &ref_img_path, int &error_code,
    string &result_json, const string &xml_path, const string &pos_string)
{
    cv::Mat img_mat = cv::imread(img_path);
    cv::Mat ref_img_mat = cv::imread(ref_img_path);
    return JD_DoAnalyse(img_mat, ref_img_mat, error_code, result_json, xml_path);
}

bool Discrimination_NARI_LIB::JD_DoAnalyse(const cv::Mat &img_mat, const cv::Mat &ref_img_mat, int &error_code,
    string &result_json, const string &xml_path, const string &pos_string)
{
    vector<vector<int>> result_vec;
    if (!discriminator->process(ref_img_mat, img_mat, error_code, result_vec))
        return false;

    Json::Value root_result;
    root_result["AlgObject"] = Json::Value(Json::arrayValue);
    for (const auto& vec : result_vec)
    {
        Json::Value objectValue;
        objectValue["cls"] = 1;
        objectValue["labelname"] = "tx_pb";
        objectValue["threshold"] = static_cast<float>(1.0);
        objectValue["x1"] = vec[0];
        objectValue["y1"] = vec[1];
        objectValue["x2"] = vec[2];
        objectValue["y2"] = vec[3];
        root_result["AlgObject"].append(objectValue);
    }

    result_json = root_result.toStyledString();
    return true;
}





