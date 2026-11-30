#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <bitset>
#include <vector>
#include <string>
#include <utility>

#include "FASTDetector/FastDetector.h"
#include "FASTDetector/BRIEF.h"
#include "FASTDetector/DescriptorMatching.h"

enum class DetectorType
{
    Custom,
    OpenCV
};

// BRIEF settings
constexpr int kDescriptorBits = 256;
constexpr int kPatchSize = 31;
using Descriptor = std::bitset<kDescriptorBits>;

struct ImageFeatures
{
    std::vector<cv::KeyPoint> keypoints;
    std::vector<Descriptor> descriptors;
};

static void processImage(const std::string &imagePath, const int &fastThreshold, DetectorType detectorType)
{

    cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);

    if (image.empty())
    {
        std::cerr << "Error: Image " << imagePath << " could not be loaded!" << std::endl;
        return;
    }

    cv::Mat grayImage;
    cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);
    grayImage.convertTo(grayImage, CV_8UC1);
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat outputImage;

    keypoints.reserve(grayImage.rows * grayImage.cols);
    try
    {
        auto start = std::chrono::high_resolution_clock::now();

        if (detectorType == DetectorType::Custom)
        {
            FastDetector customDetector(grayImage, fastThreshold);

            customDetector.extractFeatures(keypoints);

            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> elapsedCustom = end - start;
            std::cout << "Custom FastDetector feature extraction for " << imagePath << " took " << elapsedCustom.count() << " seconds." << std::endl;
        }
        else if (detectorType == DetectorType::OpenCV)
        {
            cv::FAST(grayImage, keypoints, fastThreshold, false); // last arg is for non-maxima suppression
            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> elapsed = end - start;
            std::cout << "OpenCV FAST feature extraction for " << imagePath << " took " << elapsed.count() << " seconds." << std::endl;
        }

        cv::drawKeypoints(image, keypoints, outputImage, cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        cv::imshow(detectorType == DetectorType::Custom ? "Custom Detected Features: " : "Detected Features: " + imagePath, outputImage);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: Feature extraction failed: " << e.what() << std::endl;
    }
}

static ImageFeatures detectAndDescribe(const cv::Mat &bgr, const int &fastThreshold, const BRIEF<kDescriptorBits> &brief)
{
    cv::Mat gray, smoothed;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    ImageFeatures out;
    FastDetector detector(gray, fastThreshold);
    detector.extractFeatures(out.keypoints);
    cv::KeyPointsFilter::runByImageBorder(out.keypoints, gray.size(), kPatchSize / 2);
    cv::GaussianBlur(gray, smoothed, cv::Size(9, 9), 2, 2);

    out.descriptors = brief.generateDescriptor(out.keypoints, smoothed);
    return out;
}


/*
    BRIEF demo: detect FAST keypoints in two images, describe them with BRIEF, match the descriptors
    by Hamming distance and display the matches.
    Note BRIEF is not rotation or scale invariant, so it only works for small viewpoint changes.
*/
static void demoBRIEF(const std::string &imagePathA, const std::string &imagePathB, const int &fastThreshold)
{
    cv::Mat imageA = cv::imread(imagePathA, cv::IMREAD_COLOR);
    if (imageA.empty())
    {
        std::cerr << "Error: Image " << imagePathA << " could not be loaded!" << std::endl;
        return;
    }

    cv::Mat imageB = cv::imread(imagePathB, cv::IMREAD_COLOR);
    if (imageB.empty())
    {
        std::cerr << "Error: Image " << imagePathB << " could not be loaded!" << std::endl;
        return;
    }

    try
    {
        const BRIEF<kDescriptorBits> brief(kPatchSize); // one random pattern shared by both images

        auto start = std::chrono::high_resolution_clock::now();
        const ImageFeatures a = detectAndDescribe(imageA, fastThreshold, brief);
        const ImageFeatures b = detectAndDescribe(imageB, fastThreshold, brief);
        std::chrono::duration<double> elapsed = std::chrono::high_resolution_clock::now() - start;

        std::cout << "BRIEF-" << kDescriptorBits << ": described " << a.descriptors.size() << " and "
                  << b.descriptors.size() << " keypoints in " << elapsed.count() << " seconds." << std::endl;

        if (a.descriptors.empty() || b.descriptors.empty())
        {
            std::cerr << "No keypoints to match, try lowering the FAST threshold." << std::endl;
            return;
        }

        const int maxHammingDistance = kDescriptorBits / 4;
        const std::vector<cv::DMatch> matches = matchDescriptors<kDescriptorBits>(a.descriptors, b.descriptors, maxHammingDistance);

        double meanDistance = 0.0;
        for (const cv::DMatch &m : matches)
            meanDistance += m.distance;
        if (!matches.empty())
            meanDistance /= matches.size();

        std::cout << "BRIEF matches: " << matches.size() << " (max Hamming distance " << maxHammingDistance
                  << ", mean " << meanDistance << ")" << std::endl;

        cv::Mat matchImage;
        cv::drawMatches(imageA, a.keypoints, imageB, b.keypoints, matches, matchImage,
                        cv::Scalar::all(-1), cv::Scalar::all(-1), std::vector<char>(),
                        cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
        cv::imshow("BRIEF matches: " + imagePathA + " and " + imagePathB, matchImage);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: BRIEF demo failed: " << e.what() << std::endl;
    }
}

int main()
{
    int fastThreshold = 100;

    processImage("data/images/S1-im2.png", fastThreshold, DetectorType::Custom);
    processImage("data/images/S1-im2.png", fastThreshold, DetectorType::OpenCV);
    demoBRIEF("data/images/S1-im1.png", "data/images/S1-im2.png", fastThreshold);
    cv::waitKey(0);

    return 0;
}