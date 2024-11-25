#pragma once
#include <Eigen/Geometry>
#include <iostream>
#include "kd_tree/kd_tree_cpu_.h"
#include "kd_icp/kd_icp_.h"
#include "kd_icp/kd_icp_cpu_.h"

struct KD_ICP_2D_Traits {
  using KDTreeType             = KDTreeCPU_<KDTree_<Eigen::Vector2f> >;
  using PointType              = typename KDTreeType::PointType;
  using KDNodeType             = typename KDTreeType::KDNode;
  using NodesVectorType        = typename KDTreeType::NodesVectorType;
  using PointsVectorType       = typename KDTreeType::PointsVectorType;
  using Scalar                 = typename PointType::Scalar;
  using IsometryType           = Eigen::Transform<Scalar, 2, Eigen::Isometry>;
  using PerturbationType       = Eigen::Matrix<Scalar, 3, 1>;
  using JacobianType           = Eigen::Matrix<Scalar, 1, 3>;
  using HessianType            = Eigen::Matrix<Scalar, 3, 3>;
  using CoefficientType        = Eigen::Matrix<Scalar, 3, 1>;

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

  inline int errorAndJacobian(Scalar& error,
                              JacobianType& J,
                              const PointType& p_fixed,
                              const PointType& n_fixed,
                              const PointType& p_moving,
                              const PointType& n_moving) const;
};

using KD_ICP_2D=KD_ICP_CPU_<KD_ICP_2D_Traits>;

