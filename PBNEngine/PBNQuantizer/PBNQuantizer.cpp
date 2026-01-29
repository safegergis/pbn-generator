#include "PBNQuantizer.hpp"
#include <iostream>

PBNQuantizer::QuantizeResult
PBNQuantizer::quantize(const cv::Mat &input, int numColors, bool useLab) {
  QuantizeResult result;

  std::cout << "\n=== PBNQuantizer Debug ===" << std::endl;
  std::cout << "Input size: " << input.rows << "x" << input.cols << std::endl;
  std::cout << "Requested colors: " << numColors << std::endl;
  std::cout << "Use LAB color space: " << (useLab ? "Yes" : "No") << std::endl;

  cv::Mat processImage = input.clone();

  // Convert to LAB color space if requested
  if (useLab) {
    processImage = convertToLab(input);
    std::cout << "Converted to LAB color space" << std::endl;
  }

  // Reshape image to be a list of pixels
  cv::Mat data = processImage.reshape(1, processImage.rows * processImage.cols);
  data.convertTo(data, CV_32F);

  // Apply k-means clustering
  cv::Mat labels, centers;
  cv::kmeans(data, numColors, labels,
             cv::TermCriteria(
                 cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 100, 0.1),
             3, cv::KMEANS_PP_CENTERS, centers);

  // Convert centers back to Vec3b
  centers.convertTo(centers, CV_8U);

  // Build palette
  for (int i = 0; i < centers.rows; i++) {
    cv::Vec3b color(centers.at<uchar>(i, 0), centers.at<uchar>(i, 1),
                    centers.at<uchar>(i, 2));
    result.palette.push_back(color);
  }

  // Create quantized image
  result.quantizedImage = cv::Mat(input.size(), input.type());
  for (int i = 0; i < input.rows * input.cols; i++) {
    int cluster = labels.at<int>(i);
    int row = i / input.cols;
    int col = i % input.cols;
    result.quantizedImage.at<cv::Vec3b>(row, col) = result.palette[cluster];
  }

  // Convert back from LAB if needed
  if (useLab) {
    result.quantizedImage = convertFromLab(result.quantizedImage);
  }

  // Attach labels to result;
  result.labels = labels.reshape(1, input.rows);

  std::cout << "K-means clustering complete" << std::endl;
  std::cout << "Palette colors: ";
  for (size_t i = 0; i < result.palette.size(); i++) {
    const auto &color = result.palette[i];
    std::cout << "[" << (int)color[0] << "," << (int)color[1] << ","
              << (int)color[2] << "] ";
  }
  std::cout << std::endl;
  std::cout << "Labels size: " << result.labels.rows << "x"
            << result.labels.cols << ", type: " << result.labels.type()
            << std::endl;
  double minLabel, maxLabel;
  cv::minMaxLoc(result.labels, &minLabel, &maxLabel);
  std::cout << "Label range: " << minLabel << " to " << maxLabel << std::endl;
  std::cout << "========================\n" << std::endl;

  return result;
}

cv::Mat PBNQuantizer::convertToLab(const cv::Mat &input) {
  cv::Mat lab;
  cv::cvtColor(input, lab, cv::COLOR_BGR2Lab);
  return lab;
}

cv::Mat PBNQuantizer::convertFromLab(const cv::Mat &input) {
  cv::Mat bgr;
  cv::cvtColor(input, bgr, cv::COLOR_Lab2BGR);
  return bgr;
}
