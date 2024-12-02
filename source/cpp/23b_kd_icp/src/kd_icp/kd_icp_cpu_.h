#pragma once
#include "kd_icp_.h"
#include "kd_tree/kd_tree_cpu_.h"

// cpu implementation of KD_ICP, specializes the base class
// and operates on KDTrees on cpu
// usage:
// 1. create an instance
// 2. assign a moving anf a fixed (setMoving, setFixed)
// 3. set an initial guess in X
// 4. start calling oneRound for each iteration;

template <typename TraitsType_>
struct KD_ICP_CPU_: public KD_ICP_<TraitsType_> {
  using TraitsType=TraitsType_;
  using PointType           = typename TraitsType::PointType;
  using KDNodeType          = typename TraitsType::KDNodeType;
  using Scalar              = typename TraitsType::Scalar;
  
  using IsometryType        = typename TraitsType::IsometryType;
  using PerturbationType    = typename TraitsType::PerturbationType;
  using JacobianType        = typename TraitsType::JacobianType;
  using HessianType         = typename TraitsType::HessianType;
  using CoefficientType     = typename TraitsType::CoefficientType;

  using KDTreeType          = KDTreeCPU_<PointType>;
  const KDTreeType* fixed_tree=0; 
  const KDTreeType* moving_tree=0;

  using PointsVectorType = std::vector<PointType>;
  using NodesVectorType  = std::vector<KDNodeType>;
  
  NodesVectorType moving_leaves_storage;
  void setMoving(const KDTreeType& moving);
  void setFixed(const KDTreeType& fixed);
  void buildQuadraticForm() override;

};
