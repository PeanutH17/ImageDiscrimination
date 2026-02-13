//
// Created by ZhangQuan on 2024/4/30.
//
#include "cv_method.h"

cv::Mat imgResize(cv::Mat img, int &rows, int &cols, float &ratio)
{
    int max_side = 600;
    cv::Mat img_resize;
    if ( img.rows > img.cols && img.rows > max_side )
    {
        ratio = img.rows / float(max_side);
        rows = max_side;
        cols = img.cols / ratio;
        resize(img, img_resize, cv::Size(cols, rows), cv::INTER_AREA );
    }
    else if ( img.cols > img.rows && img.cols > max_side )
    {
        ratio = img.cols / float(max_side);
        rows = img.rows / ratio;
        cols = max_side;
        resize(img, img_resize, cv::Size(cols, rows), cv::INTER_AREA);
    }
    else
    {
        cols = img.cols;
        rows = img.rows;
        img_resize = img;
        ratio = 1.0;
    }

    return img_resize;
}

int alignImages(cv::Mat &im1, cv::Mat &im2, cv::Mat &im1Reg, cv::Mat &h, bool &isvalid)
{
//#ifdef OPENCV_VESION_4
//	int MAX_MATCHES = 200;
//#else
    int MAX_MATCHES = 1000;
//#endif
    float GOOD_MATCH_PERCENT = 0.2;

    cv::Mat im1Gray, im2Gray;
    cvtColor(im1, im1Gray, cv::COLOR_BGR2GRAY);
    cvtColor(im2, im2Gray, cv::COLOR_BGR2GRAY);

    cv::Ptr<cv::ORB> orb = cv::ORB::create(MAX_MATCHES);
    vector<cv::KeyPoint> keypoints1;
    vector<cv::KeyPoint> keypoints2;
    cv::Mat description1, description2;

    orb->detect(im1Gray, keypoints1);
    orb->detect(im2Gray, keypoints2);

    orb->compute(im1Gray, keypoints1, description1);
    orb->compute(im2Gray, keypoints2, description2);

    vector<cv::DMatch> matches;
    cv::BFMatcher bfmatcher(cv::NORM_HAMMING);
    bfmatcher.match(description1, description2, matches);

    /*
    Mat im1Gray, im2Gray;
	cvtColor(im1, im1Gray, CV_BGR2GRAY);
	cvtColor(im2, im2Gray, CV_BGR2GRAY);

	SiftFeatureDetector siftDetector;
	//����KeyPoint����
	vector<KeyPoint>keypoints1;
	vector<KeyPoint>keypoints2;
	//��������
	siftDetector.detect(im1Gray, keypoints1);
	siftDetector.detect(im2Gray, keypoints2);

	//���������������� / ����������ȡ
	SiftDescriptorExtractor descriptor;
	Mat description1;
	descriptor.compute(im1Gray, keypoints1, description1);
	Mat description2;
	descriptor.compute(im2Gray, keypoints2, description2);
        std::vector<DMatch> matches;
	//	Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("BruteForce-Hamming");
	//	Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("FlannBasedMatcher-Hamming");
	BruteForceMatcher< L2<float> >matcher;
	matcher.match(description1, description2, matches, Mat());*/

    // Sort matches by score
    std::sort(matches.begin(), matches.end());
    if (matches.size() > 0)
    {
        if ( matches[0].distance > 30 )
        {
            isvalid = false;
        }
    }

    // Remove not so good matches
    if (matches.size() > 1)
    {
        // ƥ���ɸѡ
        double min_dist = 1000, max_dist = 0;
        // �ҳ�����ƥ��֮������ֵ����Сֵ
        for (int i = 0; i < description1.rows; i++)
        {
            double dist = matches[i].distance;//����������matches��
            if (dist < min_dist) min_dist = dist;
            if (dist > max_dist) max_dist = dist;
        }
        // ��������֮���ƥ�����2������С����ʱ������Ϊ��ƥ����һ�������ƥ�䡣
        // ����ʱ������֮�����С����ǳ�С����������һ������ֵ��Ϊ����
        vector<cv::DMatch> good_matches;
        for (int i = 0; i < description1.rows; i++)
        {
            if (matches[i].distance <= max(2 * min_dist, 30.0))
                good_matches.push_back(matches[i]);
        }

        //	const int numGoodMatches = matches.size() * GOOD_MATCH_PERCENT;
        //	matches.erase(matches.begin()+numGoodMatches, matches.end());

        //  Draw top matches
        //	Mat imMatches;
        //	drawMatches(im1, keypoints1, im2, keypoints2, matches, imMatches);
        //	imwrite("matches.jpg", imMatches);
        //	imshow("imMatches", imMatches);
        //	waitKey(0);


        // Extract location of good matches
        std::vector<cv::Point2f> points1, points2;

        for( size_t i = 0; i < good_matches.size(); i++ )
        {
            points1.push_back( keypoints1[good_matches[i].queryIdx ].pt );
            points2.push_back( keypoints2[good_matches[i].trainIdx ].pt );
        }

        // Find homography
        if (points1.size() <= 4)
        {
            im1Reg = im1.clone();
            return -1;
        }
        h = findHomography( points1, points2, cv::RANSAC);

        // Use homography to warp image
        warpPerspective(im1, im1Reg, h, im2.size());
        return 1;

    }
    else
    {
        im1Reg = im1.clone();
        return -1;
    }
}


int otsu(cv::Mat &img, cv::Mat &mask, int ignore_width, int mask_on)
{
    int i,j;
    int height=img.rows;
    int width=img.cols;
    float histogram[256]= {0.0};
    int size=0;
    float avgValue=0;
    int tmp = 0;
    int flag = 0;

    for(i=0+ignore_width; i<height-ignore_width; i++)
    {
        uchar* ptr_mask = mask.ptr<uchar>(i);
        for(j=0+ignore_width; j<width-ignore_width; j++){
            flag = 0;
            if (mask_on == 1)
            {
                if ( ptr_mask[j] == 0 )
                {
                    flag = 1;
                }
            }
            tmp = img.ptr<uchar>(i)[j];
            if ( tmp != 0 && flag == 0 )
            {
                histogram[tmp]++;
                size++;
            }
        }
    }

    if(size!=0)
    {
        for( i=0; i< 256; i++)	{
            histogram[i]=histogram[i]/size;
            avgValue+=i*histogram[i];
        }
    }

    int threshold = 0;
    float maxVariance=0;
    float w=0,u=0;

    for( i=0; i<256; i++){
        w+=histogram[i];
        u+=i*histogram[i];
        float t=avgValue*w-u;
        float variance=0.0;
        if (w*(1-w) != 0)
        {
            variance=t*t/(w*(1-w));
        }
        if(variance>maxVariance){
            maxVariance=variance;
            threshold=i;
        }
    }
    return threshold;
}

void Binaryzation(cv::Mat &threshold_img, cv::Mat defectImg_align, int ignore_width)
{
    int align_width = 50;
    for (int i = 0; i < threshold_img.rows; i++)
    {
        uchar* ptr_resize = defectImg_align.ptr<uchar>(i);
        uchar* ptr_seg = threshold_img.ptr<uchar>(i);
        for (int j = 0; j < threshold_img.cols; j++)
        {
            if (i < align_width || i > threshold_img.rows - align_width || j < align_width || j > threshold_img.cols - align_width)
            {
                if (ptr_resize[j * 3 + 0] == 0 && ptr_resize[j * 3 + 1] == 0 && ptr_resize[j * 3 + 2] == 0)
                {
                    ptr_seg[j] = 0;
                }
            }
            if (i < ignore_width || i > threshold_img.rows - ignore_width || j < ignore_width || j > threshold_img.cols - ignore_width)
            {
                ptr_seg[j] = 0;
            }
        }
    }

    medianBlur(threshold_img, threshold_img, 5);
    cv::Mat element = getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
//	erode(threshold_img, threshold_img, element);
    element = getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
    dilate(threshold_img, threshold_img, element);
    element = getStructuringElement(cv::MORPH_RECT, cv::Size(21, 21));
    dilate(threshold_img, threshold_img, element);
    element = getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    erode(threshold_img, threshold_img, element);
}

bool is_collision(cv::Rect rect1, cv::Rect rect2)
{
    int x1 = rect1.x;
    int y1 = rect1.y;
    int x2 = rect1.x + rect1.width;
    int y2 = rect1.y + rect1.height;

    int x3 = rect2.x;
    int y3 = rect2.y;
    int x4 = rect2.x + rect2.width;
    int y4 = rect2.y + rect2.height;

    int zx = abs(x1 + x2 -x3 - x4);
    int x  = abs(x1 - x2) + abs(x3 - x4);
    int zy = abs(y1 + y2 - y3 - y4);
    int y  = abs(y1 - y2) + abs(y3 - y4);
    if(zx <= x && zy <= y)
        return true;
    else
        return false;
//	return ( ( (x1 >=x3 && x1 < x4) || (x3 >= x1 && x3 <= x2) ) &&
//		( (y1 >=y3 && y1 < y4) || (y3 >= y1 && y3 <= y2) ) ) ? true : false;
}

void merge_rect(vector<cv::Rect> boundRect, vector<cv::Rect> &merge_boundRect)
{
    if ( boundRect.size() >= 1)
    {
        merge_boundRect.push_back(boundRect[0]);
        for (int i = 1; i < boundRect.size(); i++)
        {
            int flag = 0;
            for (int j = 0; j < merge_boundRect.size(); j++)
            {
                if ( is_collision(merge_boundRect[j], boundRect[i]))
                {
                    int x1 = merge_boundRect[j].x;
                    int y1 = merge_boundRect[j].y;
                    int x2 = merge_boundRect[j].x + merge_boundRect[j].width;
                    int y2 = merge_boundRect[j].y + merge_boundRect[j].height;

                    int x3 = boundRect[i].x;
                    int y3 = boundRect[i].y;
                    int x4 = boundRect[i].x + boundRect[i].width;
                    int y4 = boundRect[i].y + boundRect[i].height;

                    int x_min = 0, x_max = 0, y_min = 0, y_max = 0;
                    x_max = x1>x2 ? x1:x2;
                    x_max = x_max>x3 ? x_max:x3;
                    x_max = x_max>x4 ? x_max:x4;
                    x_min = x1<x2 ? x1:x2;
                    x_min = x_min<x3 ? x_min:x3;
                    x_min = x_min<x4 ? x_min:x4;
                    y_max = y1>y2 ? y1:y2;
                    y_max = y_max>y3 ? y_max:y3;
                    y_max = y_max>y4 ? y_max:y4;
                    y_min = y1<y2 ? y1:y2;
                    y_min = y_min<y3 ? y_min:y3;
                    y_min = y_min<y4 ? y_min:y4;

                    merge_boundRect[j].x = x_min;
                    merge_boundRect[j].y = y_min;
                    merge_boundRect[j].width = x_max - x_min;
                    merge_boundRect[j].height = y_max - y_min;
                    flag = 1;
                    break;
                }
            }
            if (flag == 0) merge_boundRect.push_back(boundRect[i]);
        }
    }
}

void coordTransform(vector<cv::Rect> &boundRect, cv::Mat homography, int height, int width)
{
    cv::Mat h_n, im1Reg_n;
    invert(homography, h_n);
    int xmin = 0, ymin = 0, xmax = 0, ymax = 0;

    for (int i = 0; i < boundRect.size(); i++)
    {
        xmin = boundRect[i].x;
        ymin = boundRect[i].y;
        xmax = boundRect[i].x + boundRect[i].width;
        ymax = boundRect[i].y + boundRect[i].height;

        vector<cv::Point2f> src_points(2);
        vector<cv::Point2f> det_points(2);
        src_points[0] = cv::Point(xmin, ymin);
        src_points[1] = cv::Point(xmax, ymax);
        perspectiveTransform(src_points, det_points, h_n);

        boundRect[i].x = int(det_points[0].x);
        boundRect[i].y = int(det_points[0].y);

        boundRect[i].width = int(det_points[1].x) - boundRect[i].x;
        boundRect[i].height = int(det_points[1].y) - boundRect[i].y;

        if (boundRect[i].x < 0)
        {
            boundRect[i].x = 0;
        }
        if (boundRect[i].y < 0)
        {
            boundRect[i].y = 0;
        }
        if (boundRect[i].x + boundRect[i].width > width)
        {
            boundRect[i].width = width - boundRect[i].x - 1;
        }
        if (boundRect[i].y + boundRect[i].height > height)
        {
            boundRect[i].height = height - boundRect[i].y - 1;
        }
    }
}

bool Discrimination_OPENCV::process(const cv::Mat &normalImg, const cv::Mat &defectImg,
                                    int &error_code, vector<vector<int>> &result_vec)
{
    if (normalImg.empty() || defectImg.empty())
    {
        std::cerr << "[CV METHOD] Failed to load image. " << std::endl;
        error_code = 1;
        return false;
    }

    float ratio = 1.0;
    int width = 0, height = 0;
    cv::Mat normalImg_resize, defectImg_resize;
    normalImg_resize = imgResize(normalImg, height, width, ratio);
    resize(defectImg, defectImg_resize, cv::Size(width, height), cv::INTER_AREA);

    cv::Mat defectImg_align, homography;
    bool isvalid = true;
    int is_align = 0;
    is_align = alignImages(defectImg_resize, normalImg_resize, defectImg_align, homography, isvalid);

    int error_num = 0;
    for (int i = 0; i < defectImg_align.rows; i++)
    {
        uchar* ptr_resize = defectImg_align.ptr<uchar>(i);
        for (int j = 0; j < defectImg_align.cols; j++)
        {
            if (ptr_resize[j * 3 + 0] == 0 && ptr_resize[j * 3 + 1] == 0 && ptr_resize[j * 3 + 2] == 0)
            {
                error_num++;
            }
        }
    }

    if (!isvalid || (error_num > defectImg_align.rows * defectImg_align.cols / 2.0))
    {
        int x_min, y_min, x_max, y_max;
        x_min = 0;
        y_min = 0;
        x_max = defectImg.cols-1;
        y_max = defectImg.rows-1;
        result_vec.push_back({x_min, y_min, x_max, y_max});
    }
    else
    {
        cv::Mat defectImg_align_gray, normalImg_resize_gray;
        cvtColor(defectImg_align, defectImg_align_gray, cv::COLOR_BGR2GRAY);
        cvtColor(normalImg_resize, normalImg_resize_gray, cv::COLOR_BGR2GRAY);
        cv::Scalar first_scalar = mean(defectImg_align_gray);
        cv::Scalar second_scalar = mean(normalImg_resize_gray);
        int light_offset = first_scalar.val[0] - second_scalar.val[0];

        vector<double> sigema;
        vector<double> weight;
        for (int i = 0; i < 3; i++)
        {
            weight.push_back(1.0 / 3);
        }
        sigema.push_back(30);
        sigema.push_back(100);
        sigema.push_back(200);

        cv::Mat defectImg_enhance, normalImg_enhance;
        defectImg_enhance = defectImg_align.clone();
        normalImg_enhance = normalImg_resize.clone();

        cv::Mat matchImg, matchImg_Lab;
        absdiff(defectImg_enhance, normalImg_enhance, matchImg);
        cvtColor(matchImg, matchImg_Lab, cv::COLOR_BGR2Lab);
        cv::Mat img[3];
        split(matchImg_Lab, img);

        cv::Mat match_gray, defectImg_gray, threshold_img;
        match_gray = img[0].clone();

        int ignore_width = 20;
        cvtColor(defectImg_enhance, defectImg_gray, cv::COLOR_BGR2GRAY);
        int threshold_val1 = otsu(match_gray, defectImg_align_gray, ignore_width, 1);
        threshold(match_gray, threshold_img, threshold_val1, 255, cv::THRESH_BINARY);
        int threshold_val2 = otsu(match_gray, threshold_img, ignore_width, 1);
        threshold(match_gray, threshold_img,
                  threshold_val2 -(threshold_val2 - threshold_val1) / 3, 255,
                  cv::THRESH_BINARY);

        Binaryzation(threshold_img, defectImg_align, ignore_width);

        for (int i = 0; i < threshold_img.rows; i++)
        {
            uchar* ptr_resize = defectImg_align.ptr<uchar>(i);
            uchar* ptr_seg = threshold_img.ptr<uchar>(i);
            for (int j = 0; j < threshold_img.cols; j++)
            {
                if (ptr_resize[j * 3 + 0] == 0 && ptr_resize[j * 3 + 1] == 0 && ptr_resize[j * 3 + 2] == 0)
                {
                    ptr_seg[j] = 0;
                }
                if (i < ignore_width || i > threshold_img.rows - ignore_width || j < ignore_width || j > threshold_img.cols - ignore_width)
                {
                    ptr_seg[j] = 0;
                }
            }
        }

        //	medianBlur(threshold_img, threshold_img, 5);

        cv::Mat element = getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        erode(threshold_img, threshold_img, element);
        element = getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
        dilate(threshold_img, threshold_img, element);
        element = getStructuringElement(cv::MORPH_RECT, cv::Size(23, 23));
        dilate(threshold_img, threshold_img, element);
        element = getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        erode(threshold_img, threshold_img, element);

        vector<vector<cv::Point> > contours;
        findContours(threshold_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        vector<vector<cv::Point> > contours_poly(contours.size());
        vector<cv::Rect> boundRect;
        boundRect.clear();
        for (int index = 0; index < contours.size(); index++)
        {
            cv::Rect rect = boundingRect(cv::Mat(contours[index]));
            boundRect.push_back(rect);
        }

        vector<cv::Rect> tmp_boundRect;
        vector<cv::Rect> merge_boundRect;
        merge_rect(boundRect, tmp_boundRect);
        merge_rect(tmp_boundRect, merge_boundRect);

        vector<cv::Rect> rmBoundRect;
        for (int i = 0; i < merge_boundRect.size(); i++)
        {
            if (merge_boundRect[i].x > width - ignore_width)
            {
                continue;
            }
            if (merge_boundRect[i].y > height - ignore_width)
            {
                continue;
            }
            if (merge_boundRect[i].x + merge_boundRect[i].width < ignore_width)
            {
                continue;
            }
            if (merge_boundRect[i].y + merge_boundRect[i].height < ignore_width)
            {
                continue;
            }
            rmBoundRect.push_back(merge_boundRect[i]);
        }

        vector<cv::Rect> chooseBoundRect;
        int maxId = 0, maxArea = -1, secondId = 0, secondArea = -1, area = 0;
        if (rmBoundRect.size() == 1)
        {
            chooseBoundRect.push_back(rmBoundRect[0]);
        }
        else if (rmBoundRect.size() > 1)
        {
            for (int i = 0; i < rmBoundRect.size(); i++)
            {
                area = rmBoundRect[i].height * rmBoundRect[i].width;
                if (area > maxArea)
                {
                    maxArea = area;
                    maxId = i;
                }
            }
            chooseBoundRect.push_back(rmBoundRect[maxId]);
            for (int i = 0; i < rmBoundRect.size(); i++)
            {
                if (i != maxId)
                {
                    area = rmBoundRect[i].height * rmBoundRect[i].width;
                    if (area > maxArea / 2.0) chooseBoundRect.push_back(rmBoundRect[i]);
                }
            }
            if (secondArea != -1) chooseBoundRect.push_back(rmBoundRect[secondId]);
        }

        if (is_align == 1)
        {
            coordTransform(chooseBoundRect, homography, height, width);
        }

        //vector<string> output_name;
        //output_name = splitStr(defect_list[defect_id], '.');
        //string output = OutPutPath + "/" + output_name[0] + ".txt";
        //ofstream outFile(output.c_str());
        //string line = "ID,PATH,TYPE,XMIN,YMIN,XMAX,YMAX\r\n";
        //outFile << line;
        int id = 1;
        if (chooseBoundRect.size() == 0)
        {
            stringstream str_id;
            str_id << id;
            string sid = str_id.str();
            //line = sid + "," + defect_list[defect_id] + ",0,0,0,0,0" + "\r\n";
            //outFile << line;
        }
        else
        {
            int x_min = 100000000;
            int y_min = 100000000;
            int x_max = 0;
            int y_max = 0;
            for (int i = 0; i < chooseBoundRect.size(); i++)
            {
                if (chooseBoundRect[i].x < x_min)
                {
                    x_min = chooseBoundRect[i].x;
                }
                if (chooseBoundRect[i].y < y_min)
                {
                    y_min = chooseBoundRect[i].y;
                }
                if (chooseBoundRect[i].x + chooseBoundRect[i].width > x_max)
                {
                    x_max = chooseBoundRect[i].x + chooseBoundRect[i].width;
                }
                if (chooseBoundRect[i].y + chooseBoundRect[i].height > y_max)
                {
                    y_max = chooseBoundRect[i].y + chooseBoundRect[i].height;
                }
            }
            x_min = int(x_min * ratio);
            y_min = int(y_min * ratio);
            x_max = int(x_max * ratio);
            y_max = int(y_max * ratio);

            result_vec.push_back({x_min, y_min, x_max, y_max});
        }
    }
    error_code = 0;
    return true;
}

