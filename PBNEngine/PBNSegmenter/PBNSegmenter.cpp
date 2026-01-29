#include "PBNSegmenter.hpp"
#include <iostream>

PBNSegmenter::SegmentResult
PBNSegmenter::segment(const cv::Mat &quantizedLabels,
                      const std::vector<cv::Vec3b> &palette,
                      int minRegionSize) {
  SegmentResult result;

  std::cout << "\n=== PBNSegmenter Debug ===" << std::endl;
  std::cout << "Input size: " << quantizedLabels.rows << "x"
            << quantizedLabels.cols << std::endl;
  std::cout << "Input type: " << quantizedLabels.type() << " (CV_32S="
            << CV_32S << ")" << std::endl;

  // Check input label range
  double minLabel, maxLabel;
  cv::minMaxLoc(quantizedLabels, &minLabel, &maxLabel);
  std::cout << "Input label range: " << minLabel << " to " << maxLabel
            << std::endl;
  std::cout << "Palette size: " << palette.size() << std::endl;

  // Convert labels from CV_32S to CV_8U for connectedComponents
  cv::Mat labels8U;
  quantizedLabels.convertTo(labels8U, CV_8U);
  std::cout << "Converted to CV_8U" << std::endl;

  // Find connected components
  int numComponents = cv::connectedComponents(labels8U, result.labelMap, 8, CV_32S);
  std::cout << "Connected components found: " << numComponents << std::endl;

  // Filter small regions
  // filterSmallRegions(result.labelMap, minRegionSize);

  // Count unique regions
  double minVal, maxVal;
  cv::minMaxLoc(result.labelMap, &minVal, &maxVal);
  result.numRegions = static_cast<int>(maxVal) + 1;

  std::cout << "Final region count: " << result.numRegions << std::endl;
  std::cout << "========================\n" << std::endl;

  return result;
}

void PBNSegmenter::filterSmallRegions(cv::Mat &labels, int minSize) {
  // Count pixels per label
  std::map<int, int> labelCounts;
  for (int i = 0; i < labels.rows; i++) {
    for (int j = 0; j < labels.cols; j++) {
      int label = labels.at<int>(i, j);
      labelCounts[label]++;
    }
  }

  // Merge small regions with neighbors
  for (int i = 0; i < labels.rows; i++) {
    for (int j = 0; j < labels.cols; j++) {
      int label = labels.at<int>(i, j);
      if (labelCounts[label] < minSize) {
        // Find a neighboring label with sufficient size
        int newLabel = label;
        if (i > 0)
          newLabel = labels.at<int>(i - 1, j);
        else if (j > 0)
          newLabel = labels.at<int>(i, j - 1);
        labels.at<int>(i, j) = newLabel;
      }
    }
  }
}
