#pragma once
#include <iostream>
#include "kd_tree/kd_tree_.h"
#include "kd_tree/kd_tree_predicates_.h"

/**
   mother of all KD_ICP implementations (2d, 3d)
   To instantiate an implementation build it on a traits class (see 2d/3d)
   That specifies the type of points and how to compute error and jacobian
   THE TREE SHOULD BE PRUNED WITH A GOOD LEAF PREDICATE
 */
template <typename TraitsType_>
struct KD_ICP_: public TraitsType_ {
  // inner types
  using TraitsType=TraitsType_;
  using PointType           = typename TraitsType::PointType;
  using KDNodeType          = KDNode_<PointType>;
  using Scalar              = typename TraitsType::Scalar;
  
  using IsometryType        = typename TraitsType::IsometryType;
  using PerturbationType    = typename TraitsType::PerturbationType;
  using JacobianType        = typename TraitsType::JacobianType;
  using HessianType         = typename TraitsType::HessianType;
  using CoefficientType     = typename TraitsType::CoefficientType;
    
  //parameters
  Scalar kernel_threshold=0.1;  // points with chi2>than that are kernelized and counted as outliers
  Scalar damping=1;             // damping dx=(H+damping*I)\-b

  Scalar max_error=10;          // measurements with an error > than this are dropped and counted as num_err_normal

  Scalar min_normal_cos=cos(25./180.*M_PI); // points with normals whose dot product is below this are dropped and counted as num_err_normal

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
  KDNodeType* moving_leaves=0;
  size_t      num_moving_leaves=0;

  // constructs the wuadratic problem and updates the cached variables (H,b and num_*
  // delegated to the specific implementation
  virtual void buildQuadraticForm()=0;

  // if num_measurements > min_good_measurements computes dx and applies the
  // perturbation
  bool oneRound();

  // prints the status
  std::ostream& printStatus(std::ostream& os);

  // good old dtor (cleanup)
  virtual ~KD_ICP_();
};


