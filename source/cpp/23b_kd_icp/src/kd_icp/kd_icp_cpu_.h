#pragma once
#include "kd_icp_.h"
#include "kd_tree/kd_tree_cpu_.h"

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
  bool oneRound();

  static void dumpNodes(std::ostream& os,
                        const std::vector<KDNodeType> nodes,
                        const IsometryType& iso=IsometryType::Identity()) {
    KD_ICP_<TraitsType_>::dumpNodes(os, &nodes[0], nodes.size(), iso);
  }

};
