cmake_minimum_required(VERSION 3.8)
project (kd_icp_3d)

set(CMAKE_BUILD_TYPE Release)

find_package(Eigen3 REQUIRED)


include_directories(${EIGEN3_INCLUDE_DIR})

add_library(kd_icp_3d_library kd_icp_3d.cpp)

add_executable(kd_simple kd_simple.cpp)

target_link_libraries(kd_simple
        kd_icp_3d_library)


