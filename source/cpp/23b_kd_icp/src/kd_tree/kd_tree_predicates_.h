#pragma once
#include "kd_tree_.h"

template <typename KDNodeType>
struct IsGoodLeafPredicate {
  const size_t min_points;
  using Scalar=typename KDNodeType::Scalar;
  const Scalar normal_incidence_cos=0.1f;

  __CUDA_EXPORT_INLINE__
  IsGoodLeafPredicate(size_t mp, Scalar ni=0.1f): min_points(mp), normal_incidence_cos(ni){}

  __CUDA_EXPORT_INLINE__
  bool operator()(const KDNodeType& n) const {
    using namespace std;
    if (! n.isLeaf())
      return false;
    if (! n.hasNormal())
      return false;
    Scalar normal_incidence = n._mean.dot(n._direction);
    if (fabs(normal_incidence) <= normal_incidence_cos) {
      return false;
    }
    return true;
  }
};

template <typename KDNodeType>
struct IsBadLeafPredicate {
  using Scalar=typename KDNodeType::Scalar;
  const size_t min_points;
  const Scalar normal_incidence_cos=0.1;

  __CUDA_EXPORT_INLINE__
  IsBadLeafPredicate(size_t mp, Scalar ni=0.1f): min_points(mp), normal_incidence_cos(ni){}
    
  __CUDA_EXPORT_INLINE__
  bool operator()(const KDNodeType& n) const {
    if (! n.isLeaf())
      return false;
    if (! n.hasNormal())
      return true;
    Scalar normal_incidence = n._mean.dot(n._direction);
    return fabs(normal_incidence) < normal_incidence_cos;
  }
};

template <typename KDNodeType>
struct IsLeafPredicate {

  __CUDA_EXPORT_INLINE__
  bool operator()(const KDNodeType& n) const {
    return n.isLeaf();
  }
};
