# Computer Vision Library

A from-scratch C++ implementation of classic feature detection, description and matching, built to be checked side by side against OpenCV.

Currently included:

- **FAST-9 corner detector**
- **BRIEF binary descriptor** (templated on descriptor length)
- **Brute-force Hamming matcher** with mutual nearest-neighbour check
- **SIFT** (placeholder, not implemented yet)

> OpenCV is used only for image I/O, display and basic types (`cv::Mat`, `cv::KeyPoint`, `cv::DMatch`) so results can be compared directly with OpenCV's own implementations. These are temporary and intended to be replaced with native types.

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Build and Run](#build-and-run)
- [Usage](#usage)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Features

| Component | File(s) | Status |
|-----------|---------|--------|
| FAST-9 corner detector | `FastDetector.h/.cpp` | Implemented |
| BRIEF descriptor (128 / 256 / 512 bits, any `N`) | `BRIEF.h` | Implemented |
| Hamming matcher with cross-check | `DescriptorMatching.h` | Implemented |
| Demo and OpenCV comparison | `main.cpp` | Implemented |
| SIFT | `SIFT.h/.cpp` | Placeholder (not part of the build) |

## How It Works

### FAST detector

For every pixel (excluding a 3-pixel border), the detector compares the centre pixel against the 16 pixels on a Bresenham circle of radius 3.

1. **Quick rejection.** The four compass pixels (top, bottom, left, right) are tested first. At least 2 of them must be brighter or darker than the centre by more than the threshold, otherwise the pixel is discarded early.
2. **Arc test.** The pixel is a corner if a contiguous arc of 9 circle pixels (FAST-9, with wrap-around) is all brighter or all darker than the centre by more than the threshold.

Detected corners are returned as `cv::KeyPoint`s. No non-maximum suppression is applied. A Harris response function (with Sobel gradients) is implemented but currently disabled.

### BRIEF descriptor

`BRIEF<N>` generates `N` random point pairs, sampled uniformly from a `patchSize x patchSize` window around each keypoint. Bit `j` of the descriptor is set when the first point of pair `j` is brighter than the second. The result is a `std::bitset<N>` per keypoint.

### Descriptor matching

`matchDescriptors<N>` compares every descriptor in image A with every descriptor in image B using Hamming distance (XOR + popcount). A match is kept only if:

- the two descriptors are each other's closest match (mutual nearest neighbour), and
- their distance is at most `maxDistance`.

It works with any `std::bitset<N>` descriptor, not just BRIEF. Complexity is O(|A| x |B|).

## Project Structure

```
Computer-Vision-Library/
├── CMakeLists.txt
├── main.cpp                         # demo / benchmark
├── include/
│   ├── SIFT.h
│   ├── descriptors/
│   │   └── BRIEF.h
│   ├── detectors/
│   │   └── FastDetector.h
│   └── matching/
│       └── DescriptorMatching.h
├── src/
│   ├── SIFT.cpp
│   └── detectors/
│       └── FastDetector.cpp
└── data/
    └── images/                      # test images
        ├── S1-im1.png
        └── S1-im2.png
```

## Requirements

- C++17 compiler (GCC, Clang or MSVC)
- [CMake](https://cmake.org/) 3.16 or newer
- [OpenCV](https://opencv.org/), discoverable by CMake's `find_package(OpenCV)`

## Build and Run

From the project root:

```bash
cmake -S . -B build          
cmake --build build -j

./build/ComputerVisionLibrary
```

Run the executable from the project root so the relative image paths (`data/images/...`) resolve. The demo shows several windows; press any key to close them.

The build compiles with `-Wall -Wextra -Wpedantic` on GCC and Clang.

## Usage

### Demo (`main.cpp`)

The demo does the following:

1. Runs the custom FAST detector and OpenCV's `cv::FAST` on `data/images/S1-im2.png`, prints the timing of each and displays the keypoints.
2. Detects FAST keypoints in `S1-im1.png` and `S1-im2.png`, describes them with BRIEF-256 (patch size 31), matches them (max Hamming distance 64), prints the match count and mean distance, and displays the matches.

The default FAST threshold is `130`. Adjust it for your images, and lower it if no keypoints are found.

### Detecting keypoints

```cpp
#include "FASTDetector/FastDetector.h"

cv::Mat gray = cv::imread("image.png", cv::IMREAD_GRAYSCALE);

FastDetector detector(gray, /*threshold=*/130);
std::vector<cv::KeyPoint> keypoints;
detector.extractFeatures(keypoints);
```

### Describing and matching

```cpp
#include "FASTDetector/BRIEF.h"
#include "FASTDetector/DescriptorMatching.h"

constexpr int kBits = 256;
constexpr int kPatchSize = 31;

// Use ONE BRIEF instance for both images: it holds the random sampling pattern.
const BRIEF<kBits> brief(kPatchSize);

auto describe = [&](const cv::Mat& gray, std::vector<cv::KeyPoint>& kps) {
    // Drop keypoints too close to the border for the patch to fit
    cv::KeyPointsFilter::runByImageBorder(kps, gray.size(), kPatchSize / 2);

    // BRIEF is noise sensitive, so smooth the image first
    cv::Mat smoothed;
    cv::GaussianBlur(gray, smoothed, cv::Size(9, 9), 2, 2);

    return brief.generateDescriptor(kps, smoothed);
};

auto descA = describe(grayA, keypointsA);
auto descB = describe(grayB, keypointsB);

std::vector<cv::DMatch> matches =
    matchDescriptors<kBits>(descA, descB, /*maxDistance=*/kBits / 4);
```

## Limitations

- **BRIEF is not rotation or scale invariant**, so matching only works for small viewpoint changes.
- The BRIEF sampling pattern is random, so descriptors differ between runs and between `BRIEF` instances. Always describe both images with the same instance.
- Keypoints must be at least `patchSize / 2` pixels from the image border before calling `generateDescriptor`.
- The custom FAST detector does not perform non-maximum suppression and does not set keypoint response or orientation.
- Matching is brute force and does not scale to very large descriptor sets.

## Roadmap

- [ ] Implement SIFT
- [ ] Non-maximum suppression / Harris response filtering for FAST
- [ ] Replace temporary OpenCV types (`cv::Mat`, `cv::KeyPoint`, `cv::DMatch`) with native types
- [ ] Rotation-aware descriptor (e.g. rBRIEF / ORB-style)
