cmake_minimum_required(VERSION 3.8)
project (kd_icp_3d)

set(CMAKE_BUILD_TYPE Release)

find_package(Eigen3 REQUIRED)


include_directories(${EIGEN3_INCLUDE_DIR})

add_executable(kd_icp_3d_test kd_icp_3d_test.cpp)
add_executable(kd_icp_2d_test kd_icp_2d_test.cpp)



