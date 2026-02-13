//
// Created by ZhangQuan on 2024/5/6.
//
#include <algorithm>
#include <fstream>
#include <jsoncpp/json/json.h>

#include "dl_method.h"

static float ov_thresh = 0.5;
static float ratio_threshold = 1.1;
static vector<string> meter_vec = {"SF6ylb", "xldlb", "ylb", "ywj",
                                   "bjdsyc_ywj", "ywb", "qtzzb", "ywc"};
static vector<string> return_vec = {"jyz_pl", "hxq_gjtps", "hxq_yfps", "bj_bpps",
                                    "knite","sly_dmyw","gcc_ps","yw_gkxfw","yw_nc"};
static vector<string> common_return_vec = {"jyz_pl","hxq_gjtps","hxq_yfps","bj_bpps"};
static vector<string> common_process_vec = {"person","jyz_pl","hxq_gjtps","hxq_yfps",
                                            "bj_bpps","knite","yw_gkxfw"};
static vector<string> final_vec = {"jyz_pl","hxq_gjtps","hxq_yfps","bj_bpps",
                                   "knite","sly_dmyw","yw_gkxfw","yw_nc"};


static float cal_match_det_iou(const MatchDet& box1, const MatchDet& box2)
{
    // 计算交集的左上角和右下角坐标
    int intersection_x1 = max(box1.x_min, box2.x_min);
    int intersection_y1 = max(box1.y_min, box2.y_min);
    int intersection_x2 = min(box1.x_max, box2.x_max);
    int intersection_y2 = min(box1.y_max, box2.y_max);

    auto calculateArea = [](int x_min, int y_min, int x_max, int y_max)
            {return (x_max - x_min) * (y_max - y_min);};

    int intersection_area = calculateArea(intersection_x1, intersection_y1, intersection_x2, intersection_y2);
    int area_box1 = calculateArea(box1.x_min, box1.y_min, box1.x_max, box1.y_max);
    int area_box2 = calculateArea(box2.x_min, box2.y_min, box2.x_max, box2.y_max);
    int union_area = area_box1 + area_box2 - intersection_area;

    float iou = (float) intersection_area / float(union_area);

    return iou;
}

static bool compare_det(const MatchDet& det1, const MatchDet& det2, int condition)
{
    if (condition == 0)
    {
        if (det1.x_center != det2.x_center) return det1.x_center < det2.x_center;
        else return det1.y_center < det2.y_center;
    }
    else
    {
        if (det1.y_center != det2.y_center) return det1.y_center < det2.y_center;
        else return det1.x_center < det2.x_center;
    }
}


Discrimination_SIAMESE::Discrimination_SIAMESE()
{
    siamese_net = new InceptionSiamese(0, "/code/EngineInference/models/siamese-32.engine");
    detector_bdqx = new Detector_NARI_LIB();
    if (!detector_bdqx->JD_Init("/code/ImageDiscrimination/cfg/config/model0322_640.json"))
    {
        cout << "[DL_METHOD] Detector_NARI_LIB init failed" << endl;
        exit(EXIT_FAILURE);
    }

    detector_bdzt = new Detector_NARI_LIB();
    if (!detector_bdzt->JD_Init("/code/ImageDiscrimination/cfg/config/zhabest_480.json"))
    {
        cout << "[DL_METHOD] Detector_NARI_LIB init failed" << endl;
        exit(EXIT_FAILURE);
    }
    detector_coco = new Detector_NARI_LIB();
    if (!detector_coco->JD_Init("/code/ImageDiscrimination/cfg/config/fzhyolov8x_608.json"))
    {
        cout << "[DL_METHOD] Detector_NARI_LIB init failed" << endl;
        exit(EXIT_FAILURE);
    }

    cout << "[DL_METHOD] Discrimination init success" << endl;
}

Discrimination_SIAMESE::~Discrimination_SIAMESE()
{
    delete siamese_net;

    detector_bdzt->JD_Delete();
    delete detector_bdzt;
    detector_bdzt = nullptr;

    detector_bdqx->JD_Delete();
    delete detector_bdqx;
    detector_bdqx = nullptr;

    detector_coco->JD_Delete();
    delete detector_coco;
    detector_coco = nullptr;
}


bool Discrimination_SIAMESE::match_boxes(const vector<MatchDet>& det_vec,
                                         const vector<MatchDet>& det_ref_vec,
                                         vector<MatchDet> &matched_det_vec,
                                         vector<MatchDet> &matched_det_ref_vec)
 {
#ifdef DEBUG_MODE
    cout << "det_vec:" << endl;
    for (const auto& det : det_vec)
    {
        cout << det.part_name << " " << det.status_name << " " << det.x_min << " "
        << det.y_min << " " << det.x_max << " " << det.y_max << " "
        << det.x_center << " " << det.y_center << " "
        << det.score << " " << det.match_idx << endl;
    }

    cout << "det_ref_vec:" << endl;
    for (const auto& det : det_ref_vec)
    {
        cout << det.part_name << " " << det.status_name << " " << det.x_min << " "
        << det.y_min << " " << det.x_max << " " << det.y_max << " "
        << det.x_center << " " << det.y_center << " "
        << det.score << " " << det.match_idx << endl;
    }
#endif

    map<string, vector<MatchDet>> det_map, det_ref_map;
    for (const auto& det : det_vec)
    {
        det_map[det.part_name].push_back(det);
    }
    for (const auto& det : det_ref_vec)
    {
        det_ref_map[det.part_name].push_back(det);
    }

#ifdef DEBUG_MODE
    cout << "det_map: " << endl;
    for (const auto& entry : det_map)
    {
        cout << "\tKey: " << entry.first << endl;
        cout << "\tValues:" << endl;
        for (const auto& det : entry.second)
        {
            cout << "\t\tpart_name: " << det.part_name << ", status_name: " << det.status_name
                 << ", score: " << det.score << ", match_idx: " << det.match_idx << endl;
        }
        cout << endl;
    }
    cout << "det_ref_map: " << endl;
    for (const auto& entry : det_ref_map)
    {
        cout << "\tKey: " << entry.first << endl;
        cout << "\tValues:" << endl;
        for (const auto& det : entry.second)
        {
            cout << "\t\tpart_name: " << det.part_name << ", status_name: " << det.status_name
                 << ", score: " << det.score << ", match_idx: " << det.match_idx << endl;
        }
        cout << endl;
    }
#endif

    set<string> common_keys, common_kgg_keys;
    for (const auto& entry : det_map)
    {
        if (det_ref_map.count(entry.first) > 0)
        {
            if (entry.first=="yb" || entry.first=="kk" || entry.first=="zsd")
                common_kgg_keys.insert(entry.first);
            else common_keys.insert(entry.first);
        }
    }

#ifdef DEBUG_MODE
    cout << "common_keys：" << endl;
    for (const auto& key : common_keys) cout << key << endl;
    cout << "common_kgg_keys：" << endl;
    for (const auto& key : common_kgg_keys) cout << key << endl;
#endif

    int global_match_id = 1;

    for (const auto& key : common_kgg_keys)
    {
        vector<MatchDet> objs_0, objs_1;
        if (det_map[key].size() >= det_ref_map[key].size())
        {
            objs_0 = det_map[key];
            objs_1 = det_ref_map[key];
        }
        else
        {
            objs_0 = det_ref_map[key];
            objs_1 = det_map[key];
        }

        int max_x_center = numeric_limits<int>::min();
        int min_x_center = numeric_limits<int>::max();
        int max_y_center = numeric_limits<int>::min();
        int min_y_center = numeric_limits<int>::max();

        for (const auto& obj : objs_0)
        {
            if (obj.x_center > max_x_center) max_x_center = obj.x_center;
            if (obj.x_center < min_x_center) min_x_center = obj.x_center;
            if (obj.y_center > max_y_center) max_y_center = obj.y_center;
            if (obj.y_center < min_y_center) min_y_center = obj.y_center;
        }
#ifdef DEBUG_MODE
        cout << "x_center 的最小值：" << min_x_center << "  x_center 的最大值：" << max_x_center << endl;
        cout << "y_center 的最小值：" << min_y_center << "  y_center 的最大值：" << max_y_center << endl;
#endif

        vector<size_t> sort_indices_obj_0(objs_0.size());
        for (size_t i = 0; i < sort_indices_obj_0.size(); ++i) sort_indices_obj_0[i] = i;
        vector<size_t> sort_indices_obj_1(objs_1.size());
        for (size_t i = 0; i < sort_indices_obj_1.size(); ++i) sort_indices_obj_1[i] = i;

        int sort_condition;
        if ((max_x_center-min_x_center) > (max_y_center-min_y_center)) sort_condition = 0;
        else sort_condition = 1;

        sort(sort_indices_obj_0.begin(), sort_indices_obj_0.end(), [&](size_t i, size_t j)
        {
            return compare_det(objs_0[i], objs_0[j], sort_condition);
        });

        sort(sort_indices_obj_1.begin(), sort_indices_obj_1.end(), [&](size_t i, size_t j)
        {
            return compare_det(objs_1[i], objs_1[j], sort_condition);
        });

#ifdef DEBUG_MODE
        if (sort_condition==1) cout << "按照Y排序" << endl;
        else cout << "按照X排序" << endl;
        cout << "obj_0：" << endl;
        for (unsigned long i : sort_indices_obj_0)
        {
            cout << i << " " << objs_0[i].x_center << " "
                 << objs_0[i].y_center << endl;
        }
        cout << endl;
        cout << "obj_1：" << endl;
        for (unsigned long i : sort_indices_obj_1)
        {
            cout << i << " " << objs_1[i].x_center << " "
                 << objs_1[i].y_center << endl;
        }
        cout << endl;
#endif

        int best_match_score = 0;
        vector<int> best_matched_0(objs_0.size(), 0);
        vector<int> best_matched_1(objs_0.size(), 0);

        for (auto const &i : sort_indices_obj_0)
        {
            int temp_match_id = 1;
            vector<int> matched_0(objs_0.size(), 0);
            vector<int> matched_1(objs_1.size(), 0);

            int align_c_x = objs_1[sort_indices_obj_1[0]].x_center - objs_0[i].x_center;
            int align_c_y = objs_1[sort_indices_obj_1[0]].y_center - objs_0[i].y_center;

            vector<MatchDet> objs_1_offset = objs_1;

//#ifdef DEBUG_MODE
//            cout << "offset: " << align_c_x << " " << align_c_y << endl;
//            cout << "Before offset： " << endl;
//            for (auto &obj : objs_1_offset)
//                cout << obj.x_center << " " <<  obj.y_center << endl;
//#endif

            for (auto &obj : objs_1_offset)
            {
                obj.x_center -= align_c_x;
                obj.y_center -= align_c_y;
            }

//#ifdef DEBUG_MODE
//            cout << "After offset： " << endl;
//            for (auto &obj : objs_1_offset)
//                cout << obj.x_center << " " <<  obj.y_center << endl;
//#endif

            for (auto const &j : sort_indices_obj_1)
            {
                int best_idx_h = -1;
                int best_d = 1000000;

                for (auto const &h : sort_indices_obj_0)
                {
                    if (matched_0[h]!=0) continue;

                    int distance_x = abs(objs_1_offset[j].x_center - objs_0[h].x_center);

                    if (distance_x<=objs_0[h].x_min && distance_x<best_d)
                    {
                        best_d = distance_x;
                        best_idx_h = int(h);
                    }
                }

                if (best_idx_h >= 0)
                {
                    matched_0[best_idx_h] = temp_match_id;
                    matched_1[j] = temp_match_id;
                    temp_match_id += 1;
                }
            }

            auto match_score = matched_0.size() - count(matched_0.begin(), matched_0.end(), 0) +
                               matched_1.size() - count(matched_1.begin(), matched_1.end(), 0);

            if (match_score > best_match_score)
            {
                best_matched_0 = matched_0;
                best_matched_1 = matched_1;
                best_match_score = int(match_score);
            }
        }

#ifdef DEBUG_MODE
        cout << "best_matched_0: " << endl;
        for (auto const &item : best_matched_0)
        {
            cout << item << " ";
        }
        cout << endl;
        cout << "best_matched_1: " << endl;
        for (auto const &item : best_matched_1)
        {
            cout << item << " ";
        }
        cout << endl;
#endif

        for (size_t i = 0; i < best_matched_0.size(); ++i)
        {
            if (best_matched_0[i] > 0)
                for (size_t j = 0; j < best_matched_1.size(); ++j)
                {
                    if (best_matched_1[j]==best_matched_0[i])
                    {
                        float ratio_weight = float(objs_0[i].weight) / float(objs_1[j].weight);
                        float ratio_height = float(objs_0[i].height) / float(objs_1[j].height);
                        bool similar_ratio = 1 / ratio_threshold < ratio_weight
                                && ratio_weight < ratio_threshold
                                && 1 / ratio_threshold < ratio_height
                                && ratio_height < ratio_threshold;

                        if (objs_0[i].status_name==objs_1[j].status_name && similar_ratio)
                        {
                            objs_0[i].match_idx = global_match_id;
                            objs_1[j].match_idx = global_match_id;
                            global_match_id += 1;
                        }
                    }
                }
        }

        if (det_map[key].size() >= det_ref_map[key].size())
        {
            det_map[key] = objs_0;
            det_ref_map[key] = objs_1;
        }
        else
        {
            det_ref_map[key] = objs_0;
            det_map[key] = objs_1;
        }
    }

    for (const auto& key : common_keys)
    {
        vector<MatchDet> objs_0, objs_1;
        if (det_map[key].size() >= det_ref_map[key].size())
        {
            objs_0 = det_map[key];
            objs_1 = det_ref_map[key];
        }
        else
        {
            objs_0 = det_ref_map[key];
            objs_1 = det_map[key];
        }

        cv::Mat match_mat(int(objs_0.size()), int(objs_1.size()), CV_32SC1, cv::Scalar(0));

        for (int i = 0; i < objs_0.size(); ++i)
        {
            float max_ov = 0;
            int max_ind = -1;
            for (int j = 0; j < objs_1.size(); ++j)
            {
                float ov = cal_match_det_iou(objs_0[i], objs_1[j]);
                float ratio_weight = float(objs_0[i].weight) / float(objs_1[j].weight);
                float ratio_height = float(objs_0[i].height) / float(objs_1[j].height);
                bool similar_ratio = 1 / ratio_threshold < ratio_weight
                        && ratio_weight < ratio_threshold
                        && 1 / ratio_threshold < ratio_height
                        && ratio_height < ratio_threshold;
                bool is_same_attr = (objs_0[i].status_name == objs_1[j].status_name);

                if (find(meter_vec.begin(), meter_vec.end(), key) != meter_vec.end())
                {
                    is_same_attr = true;
                }

                if (ov > max_ov && similar_ratio && is_same_attr)
                {
                    max_ov = ov;
                    max_ind = j;
                }
            }
            if (max_ov > ov_thresh)
            {
                match_mat.at<int>(i, max_ind) = global_match_id;
                objs_0[i].match_idx = global_match_id;
                objs_1[max_ind].match_idx = global_match_id;
                global_match_id += 1;
            }
        }

        if (det_map[key].size() >= det_ref_map[key].size())
        {
            det_map[key] = objs_0;
            det_ref_map[key] = objs_1;
        }
        else
        {
            det_ref_map[key] = objs_0;
            det_map[key] = objs_1;
        }
    }

#ifdef DEBUG_MODE
    cout << "Final det_map: " << endl;
    for (const auto& entry : det_map)
    {
        cout << "\tKey: " << entry.first << endl;
        cout << "\tValues:" << endl;
        for (const auto& det : entry.second)
        {
            cout << "\t\tpart_name: " << det.part_name << ", status_name: " << det.status_name
            << ", score: " << det.score << ", match_idx: " << det.match_idx << endl;
        }
        cout << endl;
    }
    cout << "Final det_ref_map: " << endl;
    for (const auto& entry : det_ref_map)
    {
        cout << "\tKey: " << entry.first << endl;
        cout << "\tValues:" << endl;
        for (const auto& det : entry.second)
        {
            cout << "\t\tpart_name: " << det.part_name << ", status_name: " << det.status_name
                 << ", score: " << det.score << ", match_idx: " << det.match_idx << endl;
        }
        cout << endl;
    }
#endif

    for (const auto& pair : det_map)
        for (const auto& obj : pair.second)
            matched_det_vec.push_back(obj);

    for (const auto& pair : det_ref_map)
        for (const auto& obj : pair.second)
            matched_det_ref_vec.push_back(obj);

#ifdef DEBUG_MODE
    cout << "Final matched_det_vec: " << endl;
    for (const auto& obj : matched_det_vec)
    {
        cout << "\tpart_name: " << obj.part_name << ", status_name: " << obj.status_name
        << ", score: " << obj.score << ", match_idx: " << obj.match_idx << endl;
    }

    cout << "Final matched_det_ref_vec: " << endl;
    for (const auto& obj : matched_det_ref_vec)
    {
        cout << "\tpart_name: " << obj.part_name << ", status_name: " << obj.status_name
        << ", score: " << obj.score << ", match_idx: " << obj.match_idx << endl;
    }

#endif

    return true;
}

bool
Discrimination_SIAMESE::get_diff(const vector<MatchDet>& matched_det_vec,
                                 const vector<MatchDet>& matched_det_ref_vec,
                                 vector<MatchDet> &result_vec)
{
    vector<string> normal_part_name_vec;
    for (auto const & obj : matched_det_ref_vec)
    {
        normal_part_name_vec.push_back(obj.part_name);
    }

    map<int, vector<MatchDet>> pairs_map;
    for (const auto& obj : matched_det_vec)
    {
        bool in_return_vec = find(return_vec.begin(),
                                  return_vec.end(),
                                  obj.part_name) != return_vec.end();
        bool not_in_normal_part_name_vec =
                find(normal_part_name_vec.begin(),
                     normal_part_name_vec.end(),
                     obj.part_name) == normal_part_name_vec.end();
        if (in_return_vec && not_in_normal_part_name_vec)
        {
            result_vec.push_back(obj);
            return true;
        }

        pairs_map[obj.match_idx].push_back(obj);
    }

    for (const auto& obj : matched_det_ref_vec) pairs_map[obj.match_idx].push_back(obj);

    for (const auto& entry : pairs_map)
    {
        if (entry.second.size()==2)
        {
            bool is_same_part_name = entry.second[0].part_name == entry.second[1].part_name;
            bool in_common_return_vec = find(common_return_vec.begin(),
                                             common_return_vec.end(),
                                             entry.second[0].part_name) != common_return_vec.end();
            if (is_same_part_name && in_common_return_vec)
            {
                result_vec.emplace_back("cls", "cls", 0, 0, 0, 0, 0.f, -1);
                return true;
            }
        }
    }


    if (pairs_map[0].empty())
    {
        result_vec.emplace_back("cls", "cls", 0, 0, 0, 0, 0.f, -1);
        return true;
    }
    else
    {
        int n_p=0;

        MatchDet np_all("cls", "cls", 0, 0, 0, 0, 0.f, -1);
        float score_sum = 0.0f;
        int x_min = std::numeric_limits<int>::max();
        int y_min = std::numeric_limits<int>::max();
        int x_max = std::numeric_limits<int>::min();
        int y_max = std::numeric_limits<int>::min();

        for (const auto& obj : pairs_map[0])
        {
            bool in_common_process_vec = find(common_process_vec.begin(),
                                              common_process_vec.end(),
                                              obj.part_name) != common_process_vec.end();
            if (in_common_process_vec)
            {
                n_p++;
                np_all = obj;
            }

            score_sum += obj.score;
            if (obj.x_min <= x_min) x_min = obj.x_min;
            if (obj.y_min <= y_min) y_min = obj.y_min;
            if (obj.x_max >= x_max) x_max = obj.x_max;
            if (obj.y_max >= y_max) y_max = obj.y_max;
        }

        if (n_p==1)
        {
            result_vec.push_back(np_all);
            return true;
        }

        result_vec.emplace_back("cls", "cls", x_min, y_min, x_max, y_max,
                                score_sum/float(pairs_map[0].size()), -1);
        return true;
    }
}


bool Discrimination_SIAMESE::test_merge_box()
{
    std::ifstream file("/code/ImageDiscrimination/cfg/input_data.json");
    if (!file.is_open())
    {
        std::cerr << "Failed to open file." << std::endl;
        return false;
    }

    Json::Value root;
    Json::Reader reader;
    if (!reader.parse(file, root))
    {
        std::cerr << "Failed to parse JSON data." << std::endl;
        return false;
    }

    for (const auto& key : root.getMemberNames())
    {
        const Json::Value& json_one_input = root[key];
        std::cout << key << ":" << std::endl;

        vector<MatchDet> det_vec, det_ref_vec;
        for (const auto& det : json_one_input["objs_normal"])
        {
            det_ref_vec.emplace_back(det["part"].asString(), det["status"].asString(),
                                     det["xmin"].asInt(), det["ymin"].asInt(),
                                     det["xmax"].asInt(), det["ymax"].asInt(),
                                     std::stof(det["score"].asString()), 0);
        }
        for (const auto& det : json_one_input["objs_t"])
        {
            det_vec.emplace_back(det["part"].asString(), det["status"].asString(),
                                 det["xmin"].asInt(), det["ymin"].asInt(),
                                 det["xmax"].asInt(), det["ymax"].asInt(),
                                 std::stof(det["score"].asString()), 0);
        }

        vector<MatchDet> result_match_vec;
        vector<MatchDet> matched_det_vec, matched_det_ref_vec;
        match_boxes(det_vec, det_ref_vec, matched_det_vec, matched_det_ref_vec);

        cout << "origin matched_det_vec: " << endl;
        for (const auto& det : json_one_input["objs_t_m"])
        {
            cout << "\tpart_name: " << det["part"].asString()
                 << ", status_name: " << det["status"].asString()
                 << ", score: " << std::stof(det["score"].asString())
                 << ", match_idx: " << det["id"].asInt() << endl;
        }
        cout << "this matched_det_vec: " << endl;
        for (const auto& obj : matched_det_vec)
        {
            cout << "\tpart_name: " << obj.part_name << ", status_name: " << obj.status_name
                 << ", score: " << obj.score << ", match_idx: " << obj.match_idx << endl;
        }

        cout << "origin matched_det_ref_vec: " << endl;
        for (const auto& det : json_one_input["objs_normal_m"])
        {
            cout << "\tpart_name: " << det["part"].asString()
                 << ", status_name: " << det["status"].asString()
                 << ", score: " << std::stof(det["score"].asString())
                 << ", match_idx: " << det["id"].asInt() << endl;
        }
        cout << "this matched_det_ref_vec: " << endl;
        for (const auto& obj : matched_det_ref_vec)
        {
            cout << "\tpart_name: " << obj.part_name
                 << ", status_name: " << obj.status_name
                 << ", score: " << obj.score
                 << ", match_idx: " << obj.match_idx << endl;
        }

        get_diff(matched_det_vec, matched_det_ref_vec, result_match_vec);

        cout << "origin result_match_vec: " << endl;
        for (const auto& det : json_one_input["det_res"])
        {
            cout << "\t" << std::stof(det["score"].asString()) << " " << det["xmin"].asInt() << " "
                         << det["ymin"].asInt() << " " << det["xmax"].asInt() << " "
                         << det["ymax"].asInt() << " " << det["status"].asString() << endl;

        }
        cout << "this result_match_vec: " << endl;
        for (const auto& obj : result_match_vec)
        {
            cout << "\t" << obj.score << " " << obj.x_min << " "
                 << obj.y_min << " " << obj.x_max << " "
                 << obj.y_max << " " << obj.part_name << endl;
        }
        MatchDet det_result = result_match_vec[0];
    }

//    vector<MatchDet> det_vec, det_ref_vec;
//    det_vec.emplace_back("zsd", "m", 612, 34, 717, 143, 0.7476f, 0);
//    det_vec.emplace_back("zsd", "m", 770, 35, 872, 144, 0.8271f, 0);
//    det_vec.emplace_back("yb", "f", 400, 195, 540, 388, 0.8818f, 0);
//    det_vec.emplace_back("yb", "h", 1099, 200, 1195, 380, 0.894f, 0);
//    det_vec.emplace_back("yb", "f", 899, 196, 1034, 382, 0.9048f, 0);
//    det_vec.emplace_back("yb", "f", 724, 195, 868, 384, 0.9072f, 0);
//    det_vec.emplace_back("yb", "f", 568, 197, 701, 386, 0.9238, 0);
//    det_ref_vec.emplace_back("zsd", "l", 924, 38, 1028, 144, 0.6001f, 0);
//    det_ref_vec.emplace_back("zsd", "m", 611, 33, 716, 144, 0.7554f, 0);
//    det_ref_vec.emplace_back("zsd", "m", 770, 34, 873, 145, 0.8271f, 0);
//    det_ref_vec.emplace_back("yb", "h", 472, 196, 540, 386, 0.8555f, 0);
//    det_ref_vec.emplace_back("yb", "h", 1099, 200, 1195, 380, 0.8911f, 0);
//    det_ref_vec.emplace_back("yb", "f", 899, 196, 1034, 382, 0.9043f, 0);
//    det_ref_vec.emplace_back("yb", "f", 724, 195, 868, 385, 0.9072f, 0);
//    det_ref_vec.emplace_back("yb", "f", 568, 197, 701, 386, 0.9238f, 0);

//    vector<MatchDet> result_match_vec;
//    vector<MatchDet> matched_det_vec, matched_ref_vec;
//    match_boxes(det_vec, det_ref_vec, matched_det_vec, matched_ref_vec);
//    get_diff(matched_det_vec, matched_ref_vec, result_match_vec);
//
//#ifdef DEBUG_MODE
//    cout << "result_match_vec: " << endl;
//    for (const auto& obj : result_match_vec)
//    {
//        cout << "\t" << obj.score << " " << obj.x_min << " "
//             << obj.y_min << " " << obj.x_max << " "
//             << obj.y_max << " " << obj.part_name << endl;
//    }
//#endif

    return true;
}

bool Discrimination_SIAMESE::process(const cv::Mat &img_mat, const cv::Mat &ref_img_mat,
                                     int &error_code, vector<vector<int>> &result_vec)
{
    std::vector<float> siamese_result;
    siamese_net->infer(img_mat, ref_img_mat, siamese_result);

    cout << "[DL_METHOD] Siamese_result: " << endl;
    for (auto &result: siamese_result)
    {
        cout << result << " ";
    }
    cout << endl;

    string result_json_str;
    int det_error_code;
    detector_bdqx->JD_DoAnalyse(img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;
    detector_bdzt->JD_DoAnalyse(img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;
    detector_coco->JD_DoAnalyse(img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;

    detector_bdqx->JD_DoAnalyse(ref_img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;
    detector_bdzt->JD_DoAnalyse(ref_img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;
    detector_coco->JD_DoAnalyse(ref_img_mat, det_error_code, result_json_str);
    cout << result_json_str << endl;


//    bool in_final_vec = find(final_vec.begin(), final_vec.end(), det_result.part_name) != final_vec.end();
//    if (in_final_vec && det_result.score>0.3)
//    {
//        result_vec.push_back({det_result.x_min, det_result.y_min, det_result.x_max, det_result.y_max});
//        return true;
//    }
//    else if (siamese_result[0] > 0.9)
//    {
//        result_vec.push_back({int(siamese_result[1]), int(siamese_result[2]),
//                              int(siamese_result[3]), int(siamese_result[4])});
//        return true;
//    }
//
//    else if (siamese_result[0] > det_result.score)
//    {
//        result_vec.push_back({int(siamese_result[1]), int(siamese_result[2]),
//                              int(siamese_result[3]), int(siamese_result[4])});
//        return true;
//    }
//    else
//    {
//        result_vec.push_back({det_result.x_min, det_result.y_min, det_result.x_max, det_result.y_max});
//        return true;
//    }

    return true;
}

