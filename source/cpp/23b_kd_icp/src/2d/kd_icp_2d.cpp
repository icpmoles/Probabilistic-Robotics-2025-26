#include "kd_icp_2d.h"
#include "kd_icp/kd_icp_impl_.h"
#include "kd_icp/kd_icp_cpu_impl_.h"

// explicit instantiation
template struct KD_ICP_<KD_ICP_2D_Traits>; 
template struct KD_ICP_CPU_<KD_ICP_2D_Traits>; 
