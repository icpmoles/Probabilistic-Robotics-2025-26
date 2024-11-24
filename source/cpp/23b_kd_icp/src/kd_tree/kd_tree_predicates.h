#pragma once
#include "kd_tree.h"

template <typename KDTreeType>
struct IsGoodLeafPredicate {
  const size_t min_points;
  using Scalar=typename KDTreeType::Scalar;
  const Scalar normal_incidence_cos=0.1f;
  IsGoodLeafPredicate(size_t mp, Scalar ni=0.1f): min_points(mp), normal_incidence_cos(ni){}
  inline bool operator()(const KDTreeType& n) const {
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

template <typename KDTreeType>
struct IsBadLeafPredicate {
  using Scalar=typename KDTreeType::Scalar;
  const size_t min_points;
  const Scalar normal_incidence_cos=0.1;
  IsBadLeafPredicate(size_t mp, Scalar ni=0.1f): min_points(mp), normal_incidence_cos(ni){}
    
  inline bool operator()(const KDTreeType& n) const {
    if (! n.isLeaf())
      return false;
    if (! n.hasNormal())
      return true;
    Scalar normal_incidence = n._mean.dot(n._direction);
    return fabs(normal_incidence) < normal_incidence_cos;
  }
};

template <typename KDTreeType>
struct IsLeafPredicate {
  inline bool operator()(const KDTreeType& n) const {
    return n.isLeaf();
  }
};
