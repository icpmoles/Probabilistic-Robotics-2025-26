add_executable(kd_icp_3d_test kd_icp_3d_test.cpp get_time.cpp typedefs_3d.cpp)
target_link_libraries(kd_icp_3d_test kd_icp_3d_library kd_tree_library)

add_executable(kd_icp_2d_test kd_icp_2d_test.cpp get_time.cpp typedefs_2d.cpp)
target_link_libraries(kd_icp_2d_test kd_icp_2d_library kd_tree_library)

# add_executable(kd_icp_2d_cuda_test kd_icp_2d_cuda_test.cpp get_time.cpp typedefs_2d.cpp)
# target_link_libraries(kd_icp_2d_cuda_test kd_icp_2d_library kd_tree_library)

# add_executable(kd_icp_2d_cpu_test kd_icp_2d_cpu_test.cpp get_time.cpp typedefs_2d.cpp)
# target_link_libraries(kd_icp_2d_cpu_test kd_icp_2d_library kd_tree_library)

# add_executable(kd_icp_3d_cuda_test kd_icp_3d_cuda_test.cpp get_time.cpp typedefs_3d.cpp)
# target_link_libraries(kd_icp_3d_cuda_test kd_icp_3d_library kd_tree_library)

# add_executable(kd_icp_3d_cpu_test kd_icp_3d_cpu_test.cpp get_time.cpp typedefs_3d.cpp)
# target_link_libraries(kd_icp_3d_cpu_test kd_icp_3d_library kd_tree_library)



