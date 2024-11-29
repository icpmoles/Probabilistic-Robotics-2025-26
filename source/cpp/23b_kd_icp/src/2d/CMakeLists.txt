add_library(kd_icp_2d_library SHARED kd_icp_2d.cpp kd_icp_2d.cu)

set_target_properties(kd_icp_2d_library PROPERTIES
                      CUDA_SEPARABLE_COMPILATION ON)
