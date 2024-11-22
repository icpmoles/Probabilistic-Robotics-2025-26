#pragma once
#include "kd_tree.h"

namespace kd_icp_3d {
  using PointType        = Eigen::Vector3f;
  using KDType           = KDNode_<PointType>;
  using ContainerType    = KDType::ContainerType;
  using Scalar           = typename PointType::Scalar;
  using IsometryType     = Eigen::Transform<Scalar, 3, Eigen::Isometry>;
  using PerturbationType = Eigen::Matrix<Scalar, 6, 1>;
  using NodesContainerType = std::vector<const KDType*>;

  struct IsGoodLeafPredicate {
    const size_t min_points;
    const Scalar normal_incidence_cos=0.1f;
    IsGoodLeafPredicate(size_t mp, float ni=0.1f): min_points(mp), normal_incidence_cos(ni){}
    inline bool operator()(const KDType& n) const {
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

  struct IsBadLeafPredicate {
    const size_t min_points;
    const Scalar normal_incidence_cos=0.1;
    IsBadLeafPredicate(size_t mp, float ni=0.1f): min_points(mp), normal_incidence_cos(ni){}
    
    inline bool operator()(const KDType& n) const {
      if (! n.isLeaf())
        return false;
      if (! n.hasNormal())
        return true;
      Scalar normal_incidence = n._mean.dot(n._direction);
      return fabs(normal_incidence) < normal_incidence_cos;
    }
  };

  struct IsLeafPredicate {
    inline bool operator()(const KDType& n) const {
      return n.isLeaf();
    }
  };
}
