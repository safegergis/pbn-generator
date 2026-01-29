#ifndef PBNMERGER_HPP
#define PBNMERGER_HPP

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>

class PBNMerger {
public:
  struct MergeResult {
    cv::Mat finalLabelMap;
    std::vector<cv::Point> numberPositions;
  };

  MergeResult merge(const cv::Mat &labelMap,
                   const cv::Mat &quantizedImage,
                   int minRegionSize);
};

#endif // PBNMERGER_HPP
