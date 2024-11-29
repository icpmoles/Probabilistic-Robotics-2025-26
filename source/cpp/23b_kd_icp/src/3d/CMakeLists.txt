add_library(kd_icp_3d_library SHARED kd_icp_3d.cpp kd_icp_3d.cu)

set_target_properties(kd_icp_3d_library PROPERTIES
                      CUDA_SEPARABLE_COMPILATION ON)
