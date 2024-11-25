#pragma once
#include <Eigen/Core>

// this one here is flattened and ready for CUDA
template <typename PointType_>
struct KDNode_{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  using PointType=PointType_;
  using Scalar=typename PointType_::Scalar;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using KDNode=KDNode_<PointType>;

  PointType _mean=PointType::Zero();
  PointType _direction=PointType::Zero(); // direction or normal (in case of leaf)
  size_t _idx_start=0, _idx_end=0;
  int _idx_left=-1, _idx_right=-1;
  
  inline size_t size() const {return _idx_end-_idx_start;}
  
  inline bool whichSide(const PointType& v) const {
    return _direction.dot(v-_mean)>0;
  }

  inline bool isLeaf() const {
    return _idx_left<0 && _idx_right<0;
  }
  
  inline bool hasNormal() const {
    return isLeaf() && _direction.squaredNorm()>0;
  }
  
  inline PointType normal() const {
    if (! isLeaf())
      throw std::runtime_error("no leaf, no normal");
    return _direction;
  }

  inline PointType direction() const {
    if (isLeaf())
      throw std::runtime_error("is leaf, no direction");
    return _direction;
  }


  inline size_t splitRange(PointType* _points) const;
  
  inline bool label(const PointType* points,
                    const int min_points,
                    const int max_points,
                    const Scalar min_eigenvalue,
                    const Scalar normal_eigenratio);
    
  KDNode_(PointType* points,
          KDNode* nodes,
          int& idx,
          size_t start_range, size_t end_range,
          int min_points, int max_points,
          float min_eigenvalue, float normal_eigenratio);
    
  KDNode_(){}
};
