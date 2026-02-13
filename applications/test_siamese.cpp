//
// Created by ZhangQuan on 2024/4/22.
//

#include "inception_siamese.h"


int main()
{

#ifdef PLATFORM_NVIDIA
    string engine_path = "/code/EngineInference/models/siamese-32.engine";
#elif defined(PLATFORM_HUAWEI)
    string engine_path = "/code/DetectorInference/cfg/om/transmission_camera.om";
#elif defined(PLATFORM_BAIDU)
    string engine_path = "/code/DetectorInference/cfg/kunlun/transmission_camera";
#elif defined(PLATFORM_CAMBRICON)
    string engine_path = "/code/magicmind_cloud/siamese.mm";
#else
#error "Please define PLATFORM_NVIDIA or PLATFORM_HUAWEI."
#endif

    cv::Mat cv_mat;
    cv_mat = cv::imread("/code/ImageDiscrimination/test/5101_2.jpg",
                        cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    cv::Mat cv_ref_mat;
    cv_ref_mat = cv::imread("/code/ImageDiscrimination/test/5101_normal.jpg",
                            cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);

    InceptionSiamese *net;
    net = new InceptionSiamese(0, engine_path);

    std::vector<float> result_vec;

for (int i=0; i<10; i++)
    net->infer(cv_mat, cv_ref_mat, result_vec);

    for (auto &result: result_vec)
    {
        cout << result << " ";
    }
    cout << endl;

    delete net;
    return 0;
}