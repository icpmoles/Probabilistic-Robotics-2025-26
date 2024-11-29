#include "kd_icp_2d.h"
#include "kd_icp/kd_icp_impl_.h"
#include "kd_icp/kd_icp_cpu_impl_.h"

  // error function
  // (dq*p_m+dt-p_f).dot(dq*n_m+n_f)
  // the derivative of dq*p, evaluated at dq=0 is -2*skew(p)
  // returns
  //  0: ok
  // -1: normals too different
  // -2: error too large


// explicit instantiation
template struct KD_ICP_<KD_ICP_2D_Traits>; 
template struct KD_ICP_CPU_<KD_ICP_2D_Traits>; 
