#pragma once
#include <iostream>
#include "kd_tree/kd_tree_.h"
#include "kd_tree/kd_tree_predicates_.h"

template <typename TraitsType_>
struct KD_ICP_: public TraitsType_ {
  // inner types
  using TraitsType=TraitsType_;
  using KDTreeType          = typename TraitsType::KDTreeType;
  using PointType           = typename TraitsType::PointType;
  using KDNodeType          = typename TraitsType::KDNodeType;
  using PointsVectorType    = typename TraitsType::PointsVectorType;
  using NodesVectorType     = typename TraitsType::NodesVectorType;
  using Scalar              = typename TraitsType::Scalar;
  
  using IsometryType        = typename TraitsType::IsometryType;
  using PerturbationType    = typename TraitsType::PerturbationType;
  using JacobianType        = typename TraitsType::JacobianType;
  using HessianType         = typename TraitsType::HessianType;
  using CoefficientType     = typename TraitsType::CoefficientType;

    
  //parameters
  Scalar kernel_threshold=0.1;
  Scalar damping=1;
  int min_points_in_leaf=10;
  int min_good_measurements=10;

  // outputs
  Scalar chi2;        // cost (0 is good)
  int num_inliers;    // matches in the kernel range
  int num_outliers;   // matches out if the kernel range but considered for optimization
  int num_bad;        // matches with a degenerated leaf (in fixed)
  int num_err_normal; // matches dropped coz normals too different
  int num_err_fn;     // matches dropped coz error too large
  IsometryType X;     // position: moving in fixed

  
  //cached variables
  HessianType H;
  CoefficientType b;
  CoefficientType dx;
  KDNodeType** moving_leaves=0;
  size_t      num_moving_leaves=0;
  const KDTreeType* fixed_tree=0;
  const KDTreeType* moving_tree=0;

  static void dumpNodes(std::ostream& os,
                        const KDNodeType*const* nodes,
                        size_t num_nodes,
                        const IsometryType& iso=IsometryType::Identity());

};


