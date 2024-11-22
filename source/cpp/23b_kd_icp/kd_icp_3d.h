#pragma once
#include <iostream>
#include "kd_tree.h"
#include "kd_icp_3d_predicates.h"

namespace kd_icp_3d {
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
    int min_points_in_leaf=10;
    int min_good_measurements=10;
  
    //cached variables
    HessianType H;
    CoefficientType b;
    CoefficientType dx;
    NodesContainerType moving_leaves;
    const KDType* fixed_tree;

    // outputs
    Scalar chi2;        // cost (0 is good)
    int num_inliers;    // matches in the kernel range
    int num_outliers;   // matches out if the kernel range but considered for optimization
    int num_bad;        // matches with a degenerated leaf (in fixed)
    int num_err_normal; // matches dropped coz normals too different
    int num_err_fn;     // matches dropped coz error too large
    IsometryType X;     //position: moving in fixed

    void setMoving(const KDType& moving);
    void setFixed(const KDType& fixed);
    inline  int errorAndJacobian(Scalar& error,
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

