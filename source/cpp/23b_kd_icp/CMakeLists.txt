cmake_minimum_required(VERSION 3.8)
project (kd_icp_3d)

set(CMAKE_BUILD_TYPE Release)
SET(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")
SET(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/lib")

find_package(Eigen3 REQUIRED)


include_directories(${EIGEN3_INCLUDE_DIR} ${PROJECT_SOURCE_DIR}/src)

add_subdirectory(src)



