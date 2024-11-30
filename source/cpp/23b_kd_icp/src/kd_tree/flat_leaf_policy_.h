#pragma once
#include "kd_node_.h"

template <typename KDNodeType_>
struct FlatLeafPolicy_{
  using KDNodeType=KDNodeType_;
  using Scalar=typename KDNodeType::Scalar;
  using CovarianceType=typename KDNodeType::CovarianceType;
  using PointType=typename KDNodeType::PointType;
  static constexpr int Dim=KDNodeType::Dim;
  Scalar min_points=5;
  Scalar max_points=10;
  Scalar normal_incidence_cos=-1;
  Scalar eigenvalue_threshold=1e-3;
  Scalar normal_eigenratio=1e-2;
  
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
    if (fabs(n._mean.dot(eigenvectors.col(0))<normal_incidence_cos))
      return IsBadLeaf;
    return IsGoodLeaf;
  }
};
