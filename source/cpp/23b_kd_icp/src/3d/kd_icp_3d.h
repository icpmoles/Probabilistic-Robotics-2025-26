#pragma once
#include <Eigen/Geometry>
#include <iostream>
#include "kd_tree/kd_tree_cpu_.h"
#include "kd_icp/kd_icp_.h"
#include "kd_icp/kd_icp_cpu_.h"

struct KD_ICP_3D_Traits {
  using KDTreeType             = KDTreeCPU_< KDTree_<Eigen::Vector3f> >;
  using PointType              = typename KDTreeType::PointType;
  using KDNodeType             = typename KDTreeType::KDNode;
  using NodesVectorType        = typename KDTreeType::NodesVectorType;
  using PointsVectorType       = typename KDTreeType::PointsVectorType;
  using Scalar                 = typename PointType::Scalar;
 
  using IsometryType     = Eigen::Transform<Scalar, 3, Eigen::Isometry>;
  using PerturbationType = Eigen::Matrix<Scalar, 6, 1>;
  using NodesPtrContainerType = std::vector<const KDNodeType*>;
  using JacobianType        = Eigen::Matrix<Scalar, 1, 6>;
  using HessianType         = Eigen::Matrix<Scalar, 6, 6>;
  using CoefficientType     = Eigen::Matrix<Scalar, 6, 1>;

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

  inline int errorAndJacobian(Scalar& error,
                              JacobianType& J,
                              const PointType& p_fixed,
                              const PointType& n_fixed,
                              const PointType& p_moving,
                              const PointType& n_moving) const;

};

using KD_ICP_3D=KD_ICP_CPU_<KD_ICP_3D_Traits>;
