#pragma once

#include <Eigen/Geometry>

template <typename Scalar>
inline Eigen::Transform<Scalar, 3, Eigen::Isometry> v2t(const Eigen::Matrix<Scalar, 6, 1>& dx) {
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
