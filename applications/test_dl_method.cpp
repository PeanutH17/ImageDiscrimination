//
// Created by Maydog on 2024/5/13.
//


#include "dl_method.h"


int main()
{
    cv::Mat cv_mat;
    cv_mat = cv::imread("/code/ImageDiscrimination/test/0002_2.jpg",
                        cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    cv::Mat cv_ref_mat;
    cv_ref_mat = cv::imread("/code/ImageDiscrimination/test/0002_normal.jpg",
                            cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    int error_code;
    std::string result_json;
    vector<vector<int>> result_vec;

    Discrimination_SIAMESE *discriminator;
    discriminator = new Discrimination_SIAMESE;

    discriminator->process(cv_mat, cv_ref_mat, error_code, result_vec);

    delete discriminator;
    discriminator = nullptr;
}