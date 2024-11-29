#include "kd_icp_3d.h"
#include "kd_icp/kd_icp_impl_.h"
#include "kd_icp/kd_icp_cuda_impl_.cuh"

// explicit instantiation
template struct KD_ICP_CUDA_<KD_ICP_3D_Traits>; 
