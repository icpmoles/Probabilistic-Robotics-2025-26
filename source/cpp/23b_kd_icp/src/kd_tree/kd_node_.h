#pragma once
#include "cuda_common/cuda_common.h"
#include <Eigen/Core>

enum KDNodeLabel {IsNode=0, IsBadLeaf=1, IsGoodLeaf=2};

// this one here is flattened and ready for CUDA
template <typename PointType_>
struct KDNode_{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  using PointType=PointType_;
  using Scalar=typename PointType_::Scalar;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using KDNode=KDNode_<PointType>;
  using CovarianceType=Eigen::Matrix<Scalar, Dim, Dim>;

  PointType _mean=PointType::Zero();
  PointType _direction=PointType::Zero(); // direction or normal (in case of leaf)
  size_t _idx_start=0, _idx_end=0;
  int _idx_left=-1, _idx_right=-1;

  
  __CUDA_EXPORT_INLINE__
  size_t size() const {return _idx_end-_idx_start;}
  
  __CUDA_EXPORT_INLINE__
  bool whichSide(const PointType& v) const {
    return _direction.dot(v-_mean)>0;
  }

  __CUDA_EXPORT_INLINE__
  bool isLeaf() const {
    return _idx_left<0 && _idx_right<0;
  }
  
  __CUDA_EXPORT_INLINE__
  bool hasNormal() const {
    return isLeaf() && _direction.squaredNorm()>0;
  }
  
  __CUDA_EXPORT_INLINE__
  PointType normal() const {
    if (! isLeaf())
      throw std::runtime_error("no leaf, no normal");
    return _direction;
  }

  __CUDA_EXPORT_INLINE__
  PointType direction() const {
    if (isLeaf())
      throw std::runtime_error("is leaf, no direction");
    return _direction;
  }


  size_t splitRange(PointType* _points) const;
  
  template <typename LabelPolicy_>
  inline bool label(const PointType* points,
                    const LabelPolicy_& policy);
  
  template <typename LabelPolicy_>
  KDNode_(PointType* points,
          KDNode* nodes,
          int& idx,
          size_t start_range, size_t end_range,
          const LabelPolicy_& policy);
    
  __CUDA_EXPORT_INLINE__ KDNode_(){}
};

template <typename PointType_>
inline KDNode_<PointType_> operator*(const Eigen::Transform<typename PointType_::Scalar, PointType_::RowsAtCompileTime, Eigen::Isometry>& iso,
                                     const KDNode_<PointType_>& n) {
  KDNode_<PointType_> returned=n;
  returned._mean=iso*n._mean;
  returned._direction=iso.linear()*n._direction;
  return returned;
}
                              
template <typename PointType_>
std::ostream& operator << (std::ostream&, const KDNode_<PointType_>&);

