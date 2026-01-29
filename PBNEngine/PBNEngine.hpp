#ifndef PBNENGINE_HPP
#define PBNENGINE_HPP

#include "PBNMerger/PBNMerger.hpp"
#include "PBNQuantizer/PBNQuantizer.hpp"
#include "PBNSegmenter/PBNSegmenter.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

class PBNEngine {
public:
  struct Config {
    int numColors = 10;
    int minRegionSize = 100;
    bool useLab = true;
  };

  struct Result {
    cv::Mat quantizedImage;
    cv::Mat labelMap;
    std::vector<cv::Vec3b> palette;
    std::vector<cv::Point> numberPositions;
  };

  Result generate(const cv::Mat &input, const Config &config);

private:
  PBNQuantizer quantizer;
  PBNSegmenter segmenter;
  PBNMerger merger;
};

#endif // PBNENGINE_HPP
