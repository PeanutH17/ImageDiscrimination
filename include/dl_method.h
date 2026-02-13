//
// Created by ZhangQuan on 2024/5/6.
//

#ifndef IMAGEDISCRIMINATION_DL_METHOD_H
#define IMAGEDISCRIMINATION_DL_METHOD_H

#include "opencv2/opencv.hpp"

#include "inception_siamese.h"
#include "detector_nari_lib.h"

using namespace std;

struct MatchDet
{
    string part_name;
    string status_name;
    int x_min;
    int y_min;
    int x_max;
    int y_max;
    int x_center;
    int y_center;
    int weight;
    int height;
    float score;
    int match_idx;

    MatchDet(string part, string status, int x_min, int y_min, int x_max, int y_max, float s, int idx)
            : part_name(std::move(part)),
              status_name(std::move(status)),
              x_min(x_min), y_min(y_min),
              x_max(x_max), y_max(y_max),
              score(s),
              match_idx(idx),
              x_center((x_max + x_min) / 2),
              y_center((y_max + y_min) / 2),
              weight(x_max - x_min),
              height(y_max - y_min) {}
};

class Discrimination_SIAMESE
{
public:
    Discrimination_SIAMESE();
    ~Discrimination_SIAMESE();
    bool process(const cv::Mat &img_mat, const cv::Mat &ref_img_mat,
                 int &error_code, vector<vector<int>> &result_vec);
    bool test_merge_box();
private:
    InceptionSiamese *siamese_net;
    Detector_NARI_LIB *detector_bdqx;
    Detector_NARI_LIB *detector_bdzt;
    Detector_NARI_LIB *detector_coco;

    static bool match_boxes(const vector<MatchDet>& det_vec,
                            const vector<MatchDet>& det_ref_vec,
                            vector<MatchDet> &matched_det_vec,
                            vector<MatchDet> &matched_det_ref_vec);

    static bool get_diff(const vector<MatchDet>& matched_det_vec,
                         const vector<MatchDet>& matched_det_ref_vec,
                         vector<MatchDet> &result_vec);
};


#endif //IMAGEDISCRIMINATION_DL_METHOD_H
