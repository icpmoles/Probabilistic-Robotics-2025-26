#include "kd_icp_2d.h"
#include "kd_icp/kd_icp_impl_.h"
#include "kd_icp/kd_icp_cuda_impl_.cuh"

// explicit instantiation
template struct KD_ICP_CUDA_<KD_ICP_2D_Traits>; 
