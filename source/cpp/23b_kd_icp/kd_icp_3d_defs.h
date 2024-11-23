#pragma once
#include "kd_tree.h"
#include <Eigen/Geometry>
#include <iostream>

struct ICP_3D_Traits {
  using PointType        = Eigen::Vector3f;
  using KDType           = KDNode_<PointType>;
  using ContainerType    = KDType::ContainerType;
  using Scalar           = typename PointType::Scalar;
  using IsometryType     = Eigen::Transform<Scalar, 3, Eigen::Isometry>;
  using PerturbationType = Eigen::Matrix<Scalar, 6, 1>;
  using NodesContainerType = std::vector<const KDType*>;
  using JacobianType        = Eigen::Matrix<Scalar, 1, 6>;
  using HessianType         = Eigen::Matrix<Scalar, 6, 6>;
  using CoefficientType     = Eigen::Matrix<Scalar, 6, 1>;
  using NodesContainerType = std::vector<const KDType*>;
  
  template <typename Scalar>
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

  inline int KD_ICP_3D::errorAndJacobian(Scalar& error,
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
    J.block<1,3>(0,0)=(n_moving+n_fixed).transpose();
    J.block<1,3>(0,3)=2*(p_moving.cross(n_fixed)-n_moving.cross(p_fixed)).transpose();
    return 0;
  }

};

template <typename NodesContainerType, typename IsometryType>
void dumpNodes(std::ostream& os,
               const NodesContainerType& leaves,
               const IsometryType& iso) {
  for (const auto l: leaves) {
    os << (iso*l->_mean).transpose() << " "
       << (iso.linear()*l->_direction).transpose() << std::endl;
  }
}
