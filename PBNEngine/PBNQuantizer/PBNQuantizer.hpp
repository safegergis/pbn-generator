#ifndef PBNQUANTIZER_HPP
#define PBNQUANTIZER_HPP

#include <opencv2/opencv.hpp>
#include <vector>

class PBNQuantizer {
public:
  struct QuantizeResult {
    cv::Mat quantizedImage;
    cv::Mat labels;
    std::vector<cv::Vec3b> palette;
  };

  QuantizeResult quantize(const cv::Mat &input, int numColors, bool useLab);

private:
  cv::Mat convertToLab(const cv::Mat &input);
  cv::Mat convertFromLab(const cv::Mat &input);
};

#endif // PBNQUANTIZER_HPP
