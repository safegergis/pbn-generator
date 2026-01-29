#include "PBNMerger.hpp"
#include <iostream>
#include <map>
#include <queue>
#include <unordered_map>
#include <unordered_set>

PBNMerger::MergeResult PBNMerger::merge(const cv::Mat &labelMap,
                                        const cv::Mat &quantizedImage,
                                        int minRegionSize) {
  MergeResult result;
  result.finalLabelMap = labelMap.clone();

  std::cout << "\n=== PBNMerger Debug ===" << std::endl;
  std::cout << "Input label map size: " << labelMap.rows << "x"
            << labelMap.cols << std::endl;
  std::cout << "Min region size: " << minRegionSize << std::endl;

  // Step 1: Build adjacency graph and count pixels in one pass
  std::unordered_map<int, int> regionSizes;
  std::unordered_map<int, std::unordered_map<int, int>>
      adjacency; // [label1][label2] = boundary length

  std::cout << "Building adjacency graph..." << std::endl;
  for (int i = 0; i < result.finalLabelMap.rows; i++) {
    for (int j = 0; j < result.finalLabelMap.cols; j++) {
      int label = result.finalLabelMap.at<int>(i, j);
      regionSizes[label]++;

      // Check right neighbor
      if (j < result.finalLabelMap.cols - 1) {
        int neighbor = result.finalLabelMap.at<int>(i, j + 1);
        if (neighbor != label) {
          adjacency[label][neighbor]++;
          adjacency[neighbor][label]++;
        }
      }

      // Check bottom neighbor
      if (i < result.finalLabelMap.rows - 1) {
        int neighbor = result.finalLabelMap.at<int>(i + 1, j);
        if (neighbor != label) {
          adjacency[label][neighbor]++;
          adjacency[neighbor][label]++;
        }
      }
    }
  }

  std::cout << "Found " << regionSizes.size() << " regions" << std::endl;

  // Step 2: Build priority queue of small regions (min-heap by size)
  auto cmp = [](const std::pair<int, int> &a, const std::pair<int, int> &b) {
    return a.second > b.second; // min-heap
  };
  std::priority_queue<std::pair<int, int>, std::vector<std::pair<int, int>>,
                      decltype(cmp)>
      smallRegions(cmp);

  for (const auto &entry : regionSizes) {
    if (entry.second < minRegionSize) {
      smallRegions.push({entry.first, entry.second});
    }
  }

  std::cout << "Found " << smallRegions.size() << " small regions to merge"
            << std::endl;

  // Step 3: Merge small regions using label mapping
  std::unordered_map<int, int> labelMapping; // old -> new
  int mergedCount = 0;

  while (!smallRegions.empty()) {
    std::pair<int, int> top = smallRegions.top();
    int label = top.first;
    int size = top.second;
    smallRegions.pop();

    // Resolve label through mapping chain
    int currentLabel = label;
    while (labelMapping.count(currentLabel)) {
      currentLabel = labelMapping[currentLabel];
    }

    // Check if already merged or grown
    if (regionSizes[currentLabel] >= minRegionSize) {
      continue;
    }

    // Find best neighbor (most shared boundary)
    int bestNeighbor = -1;
    int maxBoundary = 0;

    for (const auto &neighborEntry : adjacency[currentLabel]) {
      int neighbor = neighborEntry.first;
      int boundaryLength = neighborEntry.second;

      // Resolve neighbor through mapping
      while (labelMapping.count(neighbor)) {
        neighbor = labelMapping[neighbor];
      }

      if (neighbor != currentLabel && boundaryLength > maxBoundary) {
        maxBoundary = boundaryLength;
        bestNeighbor = neighbor;
      }
    }

    if (bestNeighbor >= 0) {
      // Merge: map currentLabel -> bestNeighbor
      labelMapping[currentLabel] = bestNeighbor;
      regionSizes[bestNeighbor] += regionSizes[currentLabel];
      regionSizes[currentLabel] = 0;
      mergedCount++;
    }
  }

  std::cout << "Merged " << mergedCount << " small regions" << std::endl;

  // Step 4: Apply label mapping to final label map
  std::cout << "Applying label mapping..." << std::endl;
  for (int i = 0; i < result.finalLabelMap.rows; i++) {
    for (int j = 0; j < result.finalLabelMap.cols; j++) {
      int label = result.finalLabelMap.at<int>(i, j);
      while (labelMapping.count(label)) {
        label = labelMapping[label];
      }
      result.finalLabelMap.at<int>(i, j) = label;
    }
  }

  // Step 5: Calculate centroids for final regions
  std::cout << "Calculating centroids..." << std::endl;
  std::map<int, cv::Point3i> labelData;
  for (int i = 0; i < result.finalLabelMap.rows; i++) {
    for (int j = 0; j < result.finalLabelMap.cols; j++) {
      int label = result.finalLabelMap.at<int>(i, j);
      labelData[label].x += j;
      labelData[label].y += i;
      labelData[label].z += 1;
    }
  }

  std::cout << "Final region count: " << labelData.size() << std::endl;

  for (const auto &entry : labelData) {
    int label = entry.first;
    const cv::Point3i &data = entry.second;
    if (data.z > 0) {
      cv::Point centroid(data.x / data.z, data.y / data.z);
      result.numberPositions.push_back(centroid);
    }
  }

  std::cout << "Number positions calculated: "
            << result.numberPositions.size() << std::endl;
  std::cout << "========================\n" << std::endl;

  return result;
}

