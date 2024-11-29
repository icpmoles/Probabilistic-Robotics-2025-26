#pragma once
#include "cuda_common/cuda_common.h"
#include <Eigen/Geometry>
#include <iostream>
#include "kd_tree/kd_tree_cpu_.h"
#include "kd_icp/kd_icp_.h"
#include "kd_icp/kd_icp_cpu_.h"
#include "kd_icp/kd_icp_cuda_.h"

struct KD_ICP_2D_Traits {
  using PointType              = Eigen::Vector2f;
  using Scalar                 = typename PointType::Scalar;
  using KDNodeType             = KDNode_<PointType>;
  using IsometryType           = Eigen::Transform<Scalar, 2, Eigen::Isometry>;
  static constexpr int PerturbationDim = 3;
  using PerturbationType       = Eigen::Matrix<Scalar, PerturbationDim, 1>;
  using JacobianType           = Eigen::Matrix<Scalar, 1, PerturbationDim>;
  using HessianType            = Eigen::Matrix<Scalar, PerturbationDim, PerturbationDim>;
  using CoefficientType        = Eigen::Matrix<Scalar, PerturbationDim, 1>;
  // parameters
  Scalar max_error=10;
  Scalar min_normal_cos=cos(25./180.*M_PI);

  
  static inline Eigen::Transform<Scalar, 2, Eigen::Isometry> v2t(const PerturbationType& dx) {
    IsometryType dX=IsometryType::Identity();
    const Scalar& dth=dx(2);
    Scalar s=sin(dth), c=cos(dth);
    dX.linear() << c, -s, s, c;
    dX.translation()=dx.template head<2>();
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
                              Scalar max_error) {
    Scalar ne=n_fixed.dot(n_moving);
    if (ne < min_normal_cos) {
      return -1;
    }
    error=(p_moving-p_fixed).dot(n_moving+n_fixed);
    if (fabs(error) > max_error) {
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
};

using KD_ICP_2D_CPU=KD_ICP_CPU_<KD_ICP_2D_Traits>;
using KD_ICP_2D_CUDA=KD_ICP_CUDA_<KD_ICP_2D_Traits>;

