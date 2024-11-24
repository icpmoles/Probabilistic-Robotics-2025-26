#pragma once
#include <iostream>
#include "kd_tree/kd_tree.h"
#include "kd_tree/kd_tree_predicates.h"

template <typename TraitsType_>
struct KD_ICP_: public TraitsType_ {
  // inner types
  using TraitsType=TraitsType_;

  using PointType           = typename TraitsType::PointType;
  using KDType              = typename TraitsType::KDType;
  using ContainerType       = typename TraitsType::ContainerType;
  using Scalar              = typename TraitsType::Scalar;
  using IsometryType        = typename TraitsType::IsometryType;
  using PerturbationType    = typename TraitsType::PerturbationType;
  using NodesContainerType  = typename TraitsType::NodesContainerType;
  using JacobianType        = typename TraitsType::JacobianType;
  using HessianType         = typename TraitsType::HessianType;
  using CoefficientType     = typename TraitsType::CoefficientType;

    
  //parameters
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
  bool oneRound();
};

template <typename NodesContainerType, typename IsometryType>
void dumpNodes(std::ostream& os,
               const NodesContainerType& leaves,
               const IsometryType& iso=IsometryType::Identity());

