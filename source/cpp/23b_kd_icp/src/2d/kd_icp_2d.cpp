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

int KD_ICP_2D_Traits::errorAndJacobian(Scalar& error,
                                       JacobianType& J,
                                       const PointType& p_fixed,
                                       const PointType& n_fixed,
                                       const PointType& p_moving,
                                       const PointType& n_moving) const {
    
  if (n_fixed.dot(n_moving)<min_normal_cos) {
    return -1;
  }
  error=(p_moving-p_fixed).dot(n_moving+n_fixed);
  if (fabs(error>max_error)) {
    return -2;
  }
  J.block<1,2>(0,0)=(n_moving+n_fixed).transpose();
  J(0,2) =
    -n_fixed.x()*p_moving.y()
    +n_fixed.y()*p_moving.x()
    +p_fixed.y()*n_moving.y()
    -p_fixed.y()*n_moving.x();
  return 0;
}

// explicit instantiation
template struct KD_ICP_<KD_ICP_2D_Traits>; 
template struct KD_ICP_CPU_<KD_ICP_2D_Traits>; 
