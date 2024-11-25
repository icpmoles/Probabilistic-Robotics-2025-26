#pragma once
#include "kd_tree_.h"
#include "kd_tree_cpu_.h"

template <typename PointType_>
struct KDTreeCUDA_: public KDTree_<PointType_>{
  using PointType=PointType_;
  using KDNode=KDNode_<PointType>;
  using KDTreeCPUType=KDTreeCPU_<PointType>;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using Scalar=typename PointType::Scalar;
  template <typename GoodLeavesPredicate_>
  KDTreeCUDA_(const KDTreeCPUType& src, const GoodLeavesPredicate_& predicate) {
  }
  ~KDTreeCUDA_(){}
  size_t* _good_leaves_indices=0;
  size_t  _num_good_leaves=0;
  KDTreeCUDA_<PointType>* _device_self=0;
};
