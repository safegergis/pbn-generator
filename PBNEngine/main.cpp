#include <iostream>
#include <opencv2/opencv.hpp>
#include "PBNEngine.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <input_image> [num_colors] [min_region_size]" << std::endl;
    return 1;
  }

  // Load input image
  cv::Mat inputImage = cv::imread(argv[1]);
  if (inputImage.empty()) {
    std::cerr << "Error: Could not load image: " << argv[1] << std::endl;
    return 1;
  }

  // Configure engine
  PBNEngine::Config config;
  if (argc > 2) {
    config.numColors = std::atoi(argv[2]);
  }
  if (argc > 3) {
    config.minRegionSize = std::atoi(argv[3]);
  }

  std::cout << "Processing image with:" << std::endl;
  std::cout << "  - Number of colors: " << config.numColors << std::endl;
  std::cout << "  - Minimum region size: " << config.minRegionSize << std::endl;
  std::cout << "  - Using LAB color space: " << (config.useLab ? "yes" : "no") << std::endl;

  // Generate paint-by-numbers
  PBNEngine engine;
  PBNEngine::Result result = engine.generate(inputImage, config);

  // Save outputs
  std::string baseName = argv[1];
  size_t lastDot = baseName.find_last_of(".");
  if (lastDot != std::string::npos) {
    baseName = baseName.substr(0, lastDot);
  }

  std::string outputQuantized = baseName + "_quantized.png";
  std::string outputLabels = baseName + "_labels.png";

  cv::imwrite(outputQuantized, result.quantizedImage);
  std::cout << "Saved quantized image to: " << outputQuantized << std::endl;

  // Normalize label map for visualization
  cv::Mat labelVis;
  result.labelMap.convertTo(labelVis, CV_8U, 255.0 / result.labelMap.rows);
  cv::imwrite(outputLabels, labelVis);
  std::cout << "Saved label map to: " << outputLabels << std::endl;

  // Print palette
  std::cout << "\nColor palette (" << result.palette.size() << " colors):" << std::endl;
  for (size_t i = 0; i < result.palette.size(); i++) {
    cv::Vec3b color = result.palette[i];
    std::cout << "  " << i + 1 << ": RGB("
              << (int)color[2] << ", "
              << (int)color[1] << ", "
              << (int)color[0] << ")" << std::endl;
  }

  std::cout << "\nFound " << result.numberPositions.size() << " regions for numbering." << std::endl;

  // Create paint-by-numbers visualization
  std::cout << "\nGenerating paint-by-numbers visualization..." << std::endl;

  // 1. Create template (white background with black outlines and numbers)
  cv::Mat template_img = cv::Mat::ones(result.labelMap.size(), CV_8UC3) * 255;

  // Draw region boundaries
  for (int i = 0; i < result.labelMap.rows; i++) {
    for (int j = 0; j < result.labelMap.cols; j++) {
      int label = result.labelMap.at<int>(i, j);

      // Check if any neighbor has a different label (edge detection)
      bool isEdge = false;
      if (i > 0 && result.labelMap.at<int>(i - 1, j) != label) isEdge = true;
      if (i < result.labelMap.rows - 1 && result.labelMap.at<int>(i + 1, j) != label) isEdge = true;
      if (j > 0 && result.labelMap.at<int>(i, j - 1) != label) isEdge = true;
      if (j < result.labelMap.cols - 1 && result.labelMap.at<int>(i, j + 1) != label) isEdge = true;

      if (isEdge) {
        template_img.at<cv::Vec3b>(i, j) = cv::Vec3b(0, 0, 0); // Black outline
      }
    }
  }

  // 2. Create numbered overlay on quantized image
  cv::Mat numbered_img = result.quantizedImage.clone();

  // Draw numbers on both images
  for (size_t i = 0; i < result.numberPositions.size(); i++) {
    cv::Point pos = result.numberPositions[i];
    if (pos.x >= 0 && pos.y >= 0) {
      std::string number = std::to_string(i + 1);

      // Draw on template
      cv::putText(template_img, number, pos,
                  cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);

      // Draw on numbered image with white background for readability
      int baseline = 0;
      cv::Size textSize = cv::getTextSize(number, cv::FONT_HERSHEY_SIMPLEX,
                                          0.5, 1, &baseline);
      cv::Point textOrg(pos.x - textSize.width / 2, pos.y + textSize.height / 2);

      // White background rectangle
      cv::rectangle(numbered_img,
                   cv::Point(textOrg.x - 2, textOrg.y - textSize.height - 2),
                   cv::Point(textOrg.x + textSize.width + 2, textOrg.y + baseline + 2),
                   cv::Scalar(255, 255, 255), -1);

      // Black text
      cv::putText(numbered_img, number, textOrg,
                  cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
  }

  // Save visualizations
  std::string outputTemplate = baseName + "_template.png";
  std::string outputNumbered = baseName + "_numbered.png";

  cv::imwrite(outputTemplate, template_img);
  cv::imwrite(outputNumbered, numbered_img);

  std::cout << "Saved template to: " << outputTemplate << std::endl;
  std::cout << "Saved numbered preview to: " << outputNumbered << std::endl;

  return 0;
}
