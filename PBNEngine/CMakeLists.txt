cmake_minimum_required(VERSION 3.10)
project(PBNEngine)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})

# Source files
set(SOURCES
    main.cpp
    PBNEngine.cpp
    PBNQuantizer/PBNQuantizer.cpp
    PBNSegmenter/PBNSegmenter.cpp
    PBNMerger/PBNMerger.cpp
)

add_executable(pbn-generator ${SOURCES})
target_link_libraries(pbn-generator ${OpenCV_LIBS})
