#pragma once
#include <bitset>
#include <cstddef>
#include <vector>
#include <opencv2/core.hpp>

/*
    Brute-force Hamming matching (XOR + popcount) with a mutual nearest-neighbour check:
    a match a -> b is kept only if b is a's closest descriptor AND a is b's closest descriptor.
    Both directions are found in a single pass over all pairs.
    Works for any bitset descriptor, not just BRIEF.

    Temporarily returns cv::DMatch so results can be compared against OpenCV.
*/
template <std::size_t N>
std::vector<cv::DMatch> matchDescriptors(const std::vector<std::bitset<N>> &descsA,
                                         const std::vector<std::bitset<N>> &descsB,
                                         int maxDistance)
{
    const int countA = static_cast<int>(descsA.size());
    const int countB = static_cast<int>(descsB.size());
    const int noMatch = static_cast<int>(N) + 1; // larger than any possible Hamming distance

    // For each descriptor in A: its closest descriptor in B (index + distance), and vice versa
    std::vector<int> closestInB(countA, -1), distToClosestInB(countA, noMatch);
    std::vector<int> closestInA(countB, -1), distToClosestInA(countB, noMatch);

    for (int a = 0; a < countA; a++)
        for (int b = 0; b < countB; b++)
        {
            const int dist = static_cast<int>((descsA[a] ^ descsB[b]).count());
            if (dist < distToClosestInB[a]) { distToClosestInB[a] = dist; closestInB[a] = b; }
            if (dist < distToClosestInA[b]) { distToClosestInA[b] = dist; closestInA[b] = a; }
        }

    // Keep only if it's mutual and within the distance threshold
    std::vector<cv::DMatch> matches;
    for (int a = 0; a < countA; a++)
    {
        const int b = closestInB[a];
        if (b >= 0 && distToClosestInB[a] <= maxDistance && closestInA[b] == a)
            matches.emplace_back(a, b, static_cast<float>(distToClosestInB[a]));
    }
    return matches;
}