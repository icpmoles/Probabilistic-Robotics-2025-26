#pragma once
#include "kd_tree_.h"
#include "kd_tree_cpu_.h"

template <typename PointType_>
struct KDTreeCUDA_: public KDTree_<PointType_> {
  using PointType      = PointType_;
  using Scalar         = typename PointType::Scalar;
  using KDNode         = KDNode_<PointType>;
  using KDTreeType     = KDTree_<PointType>;
  using KDTreeCPUType  = KDTreeCPU_<PointType>;
  using KDTreeCUDAType = KDTreeCUDA_<PointType>;
  static constexpr int Dim=PointType::RowsAtCompileTime;

  KDTreeCUDAType* _device_self=0;
  size_t* _good_leaves_indices_ptr=0;
  size_t  _num_good_leaves=0;

  template<typename PredicateType_>
  KDTreeCUDA_(const KDTreeCPUType& host_src, const PredicateType_& predicate);  

  KDTreeCUDA_(const KDTreeCUDAType& device_src);

  ~KDTreeCUDA_();
};
