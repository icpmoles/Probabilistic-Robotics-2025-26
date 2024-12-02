#pragma once
#include "kd_tree_.h"
#include "kd_tree_cpu_.h"

/**
   GPU implementation of a tree.
   A GPU tree stores also the indices of the good leaves (according to a predicae)
 */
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

  // ctor from a CPU tree
  template<typename PredicateType_>
  KDTreeCUDA_(const KDTreeCPUType& host_src, const PredicateType_& predicate);  

  // copy ctor GPU->GPU
  KDTreeCUDA_(const KDTreeCUDAType& device_src);

  // dtor
  ~KDTreeCUDA_();
};
