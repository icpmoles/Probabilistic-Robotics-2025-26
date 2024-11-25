#pragma once
#include "kd_icp_.h"

template <typename TraitsType_>
struct KD_ICP_CPU_: public KD_ICP_<TraitsType_> {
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

  std::vector<KDNodeType*> moving_leaves_storage;
  void setMoving(const KDTreeType& moving);
  void setFixed(const KDTreeType& fixed);
  bool oneRound();

  static void dumpNodes(std::ostream& os,
                        const std::vector<KDNodeType*> nodes,
                        const IsometryType& iso=IsometryType::Identity()) {
    KD_ICP_<TraitsType_>::dumpNodes(os, &nodes[0], nodes.size(), iso);
  }

};
