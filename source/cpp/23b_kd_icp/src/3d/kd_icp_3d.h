#pragma once
#include "cuda_common/cuda_common.h"
#include <Eigen/Geometry>
#include <iostream>
#include "kd_tree/kd_tree_cpu_.h"
#include "kd_icp/kd_icp_.h"
#include "kd_icp/kd_icp_cpu_.h"
#include "kd_icp/kd_icp_cuda_.h"

struct KD_ICP_3D_Traits {
  using PointType              = Eigen::Vector3f;
  using Scalar                 = typename PointType::Scalar;
  using KDNodeType             = KDNode_<PointType>;
 
  using IsometryType     = Eigen::Transform<Scalar, 3, Eigen::Isometry>;
  static constexpr int PerturbationDim = 6;
  using PerturbationType       = Eigen::Matrix<Scalar, PerturbationDim, 1>;
  using JacobianType           = Eigen::Matrix<Scalar, 1, PerturbationDim>;
  using HessianType            = Eigen::Matrix<Scalar, PerturbationDim, PerturbationDim>;
  using CoefficientType        = Eigen::Matrix<Scalar, PerturbationDim, 1>;

  // parameters
  Scalar max_error=10;
  Scalar min_normal_cos=cos(25./180.*M_PI);

  static inline Eigen::Transform<Scalar, 3, Eigen::Isometry> v2t(const Eigen::Matrix<Scalar, 6, 1>& dx) {
    Scalar qx=dx(3);
    Scalar qy=dx(4);
    Scalar qz=dx(5);
    Scalar qw=1;
    Scalar q_norm2=qx*qx+qy*qy+qz*qz;
    if (q_norm2<0){
      qx=qy=qz=0;
      qw=1;
    } else if(q_norm2>1) {
      Scalar q_norm=sqrt(q_norm2);
      qx/=q_norm;
      qy/=q_norm; 
      qz/=q_norm;
      qw=0;
    } else {
      qw=sqrt(1-q_norm2);
    }
    const Eigen::Quaternion<Scalar> dq(qw, qx, qy, qz);
    Eigen::Transform<Scalar, 3, Eigen::Isometry> dX=Eigen::Isometry3f::Identity();
    dX.linear()=dq.toRotationMatrix();
    dX.translation()=dx.template head<3>();
    return dX;
  }

  // error function
  // (dq*p_m+dt-p_f).dot(dq*n_m+n_f)
  // the derivative of dq*p, evaluated at dq=0 is -2*skew(p)
  // returns
  //  0: ok
  // -1: normals too different
  // -2: error too large

  __CUDA_EXPORT_INLINE__
  static int errorAndJacobian(Scalar& error,
                              JacobianType& J,
                              const PointType& p_fixed,
                              const PointType& n_fixed,
                              const PointType& p_moving,
                              const PointType& n_moving,
                              Scalar min_normal_cos,
                              Scalar max_error){
    
    if (n_fixed.dot(n_moving) < min_normal_cos) {
      // #ifdef __CUDACC_
      // printf("normal: %f, threshold: %f\n", n_fixed.dot(n_moving), min_normal_cos);
      // #endif
      return -1;
    }

    error=(p_moving-p_fixed).dot(n_moving+n_fixed);
    if (fabs(error)>max_error) {
      // #ifdef __CUDACC_
      // printf("error: %f, threshold: %f\n", fabs(error), max_error);
      // #endif
      return -2;
    }

    J.block<1,3>(0,0)=(n_moving+n_fixed).transpose();
    J.block<1,3>(0,3)=2*(p_moving.cross(n_fixed)+p_fixed.cross(n_moving)).transpose();
    return 0;
  }

};

using KD_ICP_3D_CPU=KD_ICP_CPU_<KD_ICP_3D_Traits>;
using KD_ICP_3D_CUDA=KD_ICP_CUDA_<KD_ICP_3D_Traits>;
