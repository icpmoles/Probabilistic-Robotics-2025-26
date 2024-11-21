#pragma once
#include <iostream>
#include "kd_tree.h"


namespace kd_icp_3d {
  using PointType        = Eigen::Vector3f;
  using KDType           = KDNode_<PointType>;
  using ContainerType    = KDType::ContainerType;
  using Scalar           = typename PointType::Scalar;
  using IsometryType     = Eigen::Transform<Scalar, 3, Eigen::Isometry>;
  using PerturbationType = Eigen::Matrix<Scalar, 6, 1>;
  using NodesContainerType = std::vector<const KDType*>;
  
  
  struct KD_ICP_3D {
    // inner types
    using JacobianType        = Eigen::Matrix<Scalar, 1, 6>;
    using HessianType         = Eigen::Matrix<Scalar, 6, 6>;
    using CoefficientType     = Eigen::Matrix<Scalar, 6, 1>;
    using NodesContainerType = std::vector<const KDType*>;
  
    //parameters
    Scalar max_error=10;
    Scalar min_normal_cos=cos(25./180.*M_PI);
    Scalar kernel_threshold=0.1;
    Scalar damping=1;
    int min_good_measurements=10;
  
    //cached variables
    HessianType H;
    CoefficientType b;
    CoefficientType dx;
    NodesContainerType moving_leaves;
    const KDType* fixed_tree;

    // outputs
    Scalar chi2;
    int num_inliers;
    int num_outliers;
    int num_misses;
    IsometryType X; //position: moving in fixed

    void setMoving(const KDType& moving);
    void setFixed(const KDType& fixed);
    inline  bool errorAndJacobian(Scalar& error,
                                  Eigen::Matrix<Scalar,1,6>& J,
                                  const PointType& p_fixed,
                                  const PointType& n_fixed,
                                  const PointType& p_moving,
                                  const PointType& n_moving) const;
    bool oneRound();
  };

  void dumpNodes(std::ostream& os,
                 const NodesContainerType& leaves,
                 const IsometryType& iso=IsometryType::Identity());
}

