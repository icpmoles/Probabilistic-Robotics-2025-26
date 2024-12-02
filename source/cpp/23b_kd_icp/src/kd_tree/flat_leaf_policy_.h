#pragma once
#include "kd_node_.h"

/**
   Label policy to classify a node (Node, Leaf, BadLeaf)
   Used in tree construction
   A good leaf is a leaf having size > min_points and < max_points
   with a flat and well determined covariance
   Also the incidence should be good to determine a stable normal
 */
template <typename KDNodeType_>
struct FlatLeafPolicy_{
  using KDNodeType=KDNodeType_;
  using Scalar=typename KDNodeType::Scalar;
  using CovarianceType=typename KDNodeType::CovarianceType;
  using PointType=typename KDNodeType::PointType;
  static constexpr int Dim=KDNodeType::Dim;
  
  Scalar min_points=5; // if less than these bad leaf
  Scalar max_points=10; // if more than these is a node
  Scalar min_normal_incidence=0.1; //if incidence below this treshold the normal is not well defined (bad leaf)
  Scalar eigenvalue_threshold=1e-3; //if the max eigenval of covariance below this, bad leaf
  Scalar normal_eigenratio=1e-2; // if lambda_min/lambda_max above this the covariance is not flat enough. If size()>min_points it becomes a node
  
  // returns a pair
  // the first tells if the node is a leaf
  // the second tells if the node is a valid leaf
  inline KDNodeLabel operator()(const KDNodeType& n,
                                const PointType& eigenvalues,
                                const CovarianceType& eigenvectors) const {
      
    if (n.size()>max_points) return IsNode;
    if (n.size()<min_points) return IsBadLeaf;
    const Scalar lambda_max=eigenvalues(Dim-1);
    const Scalar lambda_min=eigenvalues(0);
    if(lambda_max<eigenvalue_threshold) return IsBadLeaf;

    const Scalar eigenratio=lambda_min/lambda_max;
    if (eigenratio>normal_eigenratio)
      return IsNode;
    if (fabs(n._mean.dot(eigenvectors.col(0))<min_normal_incidence))
      return IsBadLeaf;
    return IsGoodLeaf;
  }
};
