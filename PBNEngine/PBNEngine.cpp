#include "PBNEngine.hpp"
#include <iostream>

PBNEngine::Result PBNEngine::generate(const cv::Mat &input,
                                      const Config &config) {
  Result result;

  std::cout << "\n======================================" << std::endl;
  std::cout << "===   PBN ENGINE PIPELINE START    ===" << std::endl;
  std::cout << "======================================" << std::endl;
  std::cout << "Configuration:" << std::endl;
  std::cout << "  - Number of colors: " << config.numColors << std::endl;
  std::cout << "  - Min region size: " << config.minRegionSize << std::endl;
  std::cout << "  - Use LAB: " << (config.useLab ? "Yes" : "No") << std::endl;
  std::cout << std::endl;

  // Step 1: Quantize the image to reduce colors
  std::cout << "STEP 1: Quantization" << std::endl;
  auto quantizeResult =
      quantizer.quantize(input, config.numColors, config.useLab);
  result.quantizedImage = quantizeResult.quantizedImage;
  result.palette = quantizeResult.palette;

  // Step 2: Segment the quantized image into regions
  std::cout << "STEP 2: Segmentation" << std::endl;
  auto segmentResult = segmenter.segment(
      quantizeResult.labels, quantizeResult.palette, config.minRegionSize);
  result.labelMap = segmentResult.labelMap;

  // Step 3: Merge small regions and find number positions
  std::cout << "STEP 3: Merging & Number Positioning" << std::endl;
  auto mergeResult =
      merger.merge(segmentResult.labelMap, quantizeResult.quantizedImage,
                   config.minRegionSize);
  result.labelMap = mergeResult.finalLabelMap;
  result.numberPositions = mergeResult.numberPositions;

  std::cout << "\n======================================" << std::endl;
  std::cout << "===   PIPELINE COMPLETE            ===" << std::endl;
  std::cout << "======================================" << std::endl;
  std::cout << "Final Results:" << std::endl;
  std::cout << "  - Palette size: " << result.palette.size() << std::endl;
  std::cout << "  - Number positions: " << result.numberPositions.size()
            << std::endl;
  std::cout << "======================================\n" << std::endl;

  return result;
}
