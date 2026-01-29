#ifndef PBNSEGMENTER_HPP
#define PBNSEGMENTER_HPP

#include <opencv2/opencv.hpp>
#include <vector>

class PBNSegmenter {
public:
  struct SegmentResult {
    cv::Mat labelMap;
    int numRegions;
  };

  SegmentResult segment(const cv::Mat &quantizedImage,
                       const std::vector<cv::Vec3b> &palette,
                       int minRegionSize);

private:
  void connectedComponents(const cv::Mat &input, cv::Mat &labels);
  void filterSmallRegions(cv::Mat &labels, int minSize);
};

#endif // PBNSEGMENTER_HPP
