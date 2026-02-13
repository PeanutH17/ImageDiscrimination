//
// Created by ZhangQuan on 2024/4/30.
//


#include "discrimination_nari_lib.h"

int main()
{
    cv::Mat cv_mat;
    cv_mat = cv::imread("/code/ImageDiscrimination/test/frame_1.jpg",
                        cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    cv::Mat cv_ref_mat;
    cv_ref_mat = cv::imread("/code/ImageDiscrimination/test/frame_nomal.jpg",
                            cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);

//    cv::Rect cropRegion(0, 100, 1920, 880);
//    cv_mat = cv_mat(cropRegion);
//    cv_ref_mat =  cv_ref_mat(cropRegion);

    Discrimination_NARI_LIB discriminator{};
    if (!discriminator.JD_Init()) return 1;

    int error_code;
    string result_json;
    discriminator.JD_DoAnalyse(cv_mat, cv_ref_mat, error_code, result_json, "", "");
    cout << error_code << endl;
    cout << result_json << endl;

//    Json::CharReaderBuilder readerBuilder;
//    Json::Value obj;
//    std::string errs;
//    std::istringstream s(result_json);
//    if (!Json::parseFromStream(readerBuilder, s, &obj, &errs))
//    {
//        std::cerr << "Failed to parse JSON: " << errs << std::endl;
//        return -1;
//    }
//    const Json::Value& algObject = obj["AlgObject"];
//    for (const auto& target : algObject)
//    {
//        int x1 = target["x1"].asInt();
//        int y1 = target["y1"].asInt();
//        int x2 = target["x2"].asInt();
//        int y2 = target["y2"].asInt();
//        cv::rectangle(cv_mat, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
//    }
//    cv::imwrite("/code/ImageDiscrimination/test/frame_1_result.jpg", cv_mat);

    discriminator.JD_DoAnalyse(cv_mat, cv_mat, error_code, result_json);
    cout << error_code << endl;
    cout << result_json << endl;

    discriminator.JD_DoAnalyse(cv_ref_mat, cv_ref_mat, error_code, result_json);
    cout << error_code << endl;
    cout << result_json << endl;

    return 0;
}