#pragma once
#include "kd_tree_.h"

template <typename KDNodeType>
struct IsGoodLeafPredicate_ {
  using Scalar=typename KDNodeType::Scalar;

  const size_t min_points;
  const Scalar min_normal_incidence;

  __CUDA_EXPORT_INLINE__
  IsGoodLeafPredicate_(size_t mp=10, Scalar ni=0.1f): min_points(mp), min_normal_incidence(ni){}

  __CUDA_EXPORT_INLINE__
  bool operator()(const KDNodeType& n) const {
    using namespace std;
    if (! n.isLeaf())
      return false;
    if (! n.hasNormal())
      return false;
    Scalar normal_incidence = n._mean.dot(n._direction);
    if (fabs(normal_incidence) <= min_normal_incidence) {
      return false;
    }
    return true;
  }
};

template <typename KDNodeType>
struct IsLeafPredicate_ {
  __CUDA_EXPORT_INLINE__
  bool operator()(const KDNodeType& n) const {
    return n.isLeaf();
  }
};
