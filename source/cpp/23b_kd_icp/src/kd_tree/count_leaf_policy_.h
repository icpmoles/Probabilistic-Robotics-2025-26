#pragma once
#include "kd_node_.h"

/**
   Label policy to classify a node (Node, Leaf, BadLeaf)
   Used in tree construction
   A good leaf is a leaf having size > min_points and < max_points
   with a count and well determined covariance
   Also the incidence should be good to determine a stable normal
 */
template <typename KDNodeType_>
struct CountLeafPolicy_{
  using KDNodeType=KDNodeType_;
  using Scalar=typename KDNodeType::Scalar;
  using CovarianceType=typename KDNodeType::CovarianceType;
  using PointType=typename KDNodeType::PointType;
  static constexpr int Dim=KDNodeType::Dim;
  
  Scalar max_points=10; // if more than these is a node

  inline KDNodeLabel operator()(const KDNodeType& n,
                                const PointType& eigenvalues,
                                const CovarianceType& eigenvectors) const {
    if (n.size()>max_points) return IsNode;
    return IsGoodLeaf;
  }
};
