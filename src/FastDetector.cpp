#include "FASTDetector/FastDetector.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <string.h>
#include <bitset>
#include <algorithm>
#include <fstream>
#include <vector>
#include <utility>

FastDetector::FastDetector(const cv::Mat &image, const int &threshold)
{

	this->threshold = threshold;
	this->grayscaleImage = image;
	this->width = this->grayscaleImage.cols;
	this->height = this->grayscaleImage.rows;
	this->descriptorSize = descriptorSize;
}

const bool FastDetector::isCorner(const int &y, const int &x) const
{
    const uchar center = *grayscaleImage.ptr<uchar>(y, x);
    int brighter = 0, darker = 0;

    auto test = [&](int idx)
    {
        const uchar v = *grayscaleImage.ptr<uchar>(y + circle[idx].y,
                                                   x + circle[idx].x);
        brighter += isBrighter(center, v);
        darker   += isDarker(center, v);
    };

    test(0);
    test(8);
    if (brighter == 0 && darker == 0)
        return false;
    test(4);
    test(12);

    const int needed = arcLength / 4; // 3 for FAST-12, 2 for FAST-9

    if (brighter >= needed && isValidArc(y, x, true))
        return true;
    if (darker >= needed && isValidArc(y, x, false))
        return true;
    return false;
}

void FastDetector::extractFeatures(std::vector<cv::KeyPoint> &keypoints)
{

	for (int y = radius; y < height - radius; y++)
	{
		for (int x = radius; x < width - radius; x++)
		{
			if (isCorner(y, x))
			{

    			//const double response = computeHarrisResponse(x, y);

				//if (response > 0)
				{
					cv::KeyPoint keypoint;
					keypoint.pt = cv::Point2f(x, y);
					keypoint.size = 6;
					keypoints.push_back(keypoint);
				}
			}
		}
	}

	// return keypointDescriptors;
}
// https://www.cs.ubc.ca/~lowe/525/papers/calonder_eccv10.pdf
//  https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6126544
/*
void FastDetector::generateDescriptor(const int& nd, const int& x, const int& y, const double& angle) { // Generates pairs of points to compare for a BRIEF descriptor uniformally.
*/

const double FastDetector::gradX(const int &x, const int &y) const
{ // Gradient in X direction
	// Sobel Kernel on interest point
	const double gradient =
		((-1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y + 1, x - 1))) +
		 (1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y + 1, x + 1))) +
		 (-1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y - 1, x - 1))) +
		 (1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y - 1, x + 1))) +
		 (-2.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y, x - 1))) +
		 (2.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y, x + 1))));

	return gradient; // Return the computed gradient if within range
}

const double FastDetector::gradY(const int &x, const int &y) const
{ // Gradient in Y direction
	// Sobel Kernel on interest point
	const double gradient =
		((-1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y - 1, x - 1))) +
		 (-2.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y - 1, x))) +
		 (-1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y - 1, x + 1))) +
		 (1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y + 1, x - 1))) +
		 (2.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y + 1, x))) +
		 (1.0 / 8 * static_cast<double>(*grayscaleImage.ptr<uchar>(y + 1, x + 1))));

	return gradient; // normalized gradient instead normalize harris cornerness response l8r
}
double FastDetector::computeHarrisResponse(const int &x, const int &y) const
{
    double Sxx = 0, Syy = 0, Sxy = 0;

    for (int dy = -2; dy <= 2; dy++)
    {
        for (int dx = -2; dx <= 2; dx++)
        {
            const double ix = gradX(x + dx, y + dy);
            const double iy = gradY(x + dx, y + dy);
            Sxx += ix * ix;
            Syy += iy * iy;
            Sxy += ix * iy;
        }
    }

    const double det = Sxx * Syy - Sxy * Sxy;
    const double trace = Sxx + Syy;
    return det - 0.04 * trace * trace;   

}
const bool FastDetector::isDarker(const uchar &currPixel, const uchar &testPixel) const
{

	int adjustedCurrPixel = std::min(int(currPixel) + threshold, 255);
	return (testPixel > adjustedCurrPixel);
}

const bool FastDetector::isBrighter(const uchar &currPixel, const uchar &testPixel) const
{

	// Promote currPixel to int to avoid underflow before subtracting threshold
	int adjustedCurrPixel = std::max(static_cast<int>(currPixel) - threshold, 0);
	return (int(testPixel) < adjustedCurrPixel);
}

const bool FastDetector::isValidArc(
	const int &y,
	const int &x,
	const bool &isPbrighter) const
{
	const uchar *center = grayscaleImage.ptr<uchar>(y, x);
	int run = 0;

	for (int i = 0; i < 16 + arcLength - 1; i++)
	{
		const int idx = i % 16;
		const uchar v = *grayscaleImage.ptr<uchar>(y + circle[idx].y,
												   x + circle[idx].x);
		
		const bool ok = isPbrighter ? isBrighter(*center, v)
									: isDarker(*center, v);

		run = ok ? run + 1 : 0;
		if (run >= arcLength)
			return true;
	}
	return false;
}