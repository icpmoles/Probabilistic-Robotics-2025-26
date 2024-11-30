#pragma once
#include <memory>
#include "kd_icp_.h"
#include "kd_tree/kd_tree_cuda_.h"

template<typename TraitsType_>
struct KD_ICP_CUDAWorkspace_;

template <typename TraitsType_>
struct KD_ICP_CUDA_: public KD_ICP_<TraitsType_> {
  using TraitsType=TraitsType_;
  using PointType           = typename TraitsType::PointType;
  using KDNodeType          = typename TraitsType::KDNodeType;
  using KDTreeType          = KDTreeCUDA_<PointType>;
  using Scalar              = typename TraitsType::Scalar;
  
  using WorkspaceType       = KD_ICP_CUDAWorkspace_<TraitsType>;
  using IsometryType        = typename TraitsType::IsometryType;
  using PerturbationType    = typename TraitsType::PerturbationType;
  using JacobianType        = typename TraitsType::JacobianType;
  using HessianType         = typename TraitsType::HessianType;
  using CoefficientType     = typename TraitsType::CoefficientType;

  const KDTreeType *_fixed;
  const KDTreeType *_moving;
  void setMoving(const KDTreeType& moving);
  void setFixed(const KDTreeType& fixed);
  void buildQuadraticForm() override;

  WorkspaceType* _workspace=0;
  KD_ICP_CUDA_();
  ~KD_ICP_CUDA_();
};

