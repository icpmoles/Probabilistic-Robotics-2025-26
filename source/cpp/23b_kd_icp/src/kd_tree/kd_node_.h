#pragma once
#include "cuda_common/cuda_common.h"
#include <Eigen/Core>

/*Label for a tree in the node. The node can be either a leaf or not.
 If leaf it can be good or bad  (depending on the outcome of a predicate)*/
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

  //! centroid
  PointType _mean=PointType::Zero();

  //! dominant direction (if intermediate node) or normal (if leaf)
  PointType _direction=PointType::Zero();
  
  /** range in the point array*/
  size_t _idx_start=0, _idx_end=0;
  /** indices for the left and the right child in the nodes array*/
  int _idx_left=-1, _idx_right=-1;


  /**size of the points in the node*/
  __CUDA_EXPORT_INLINE__
  size_t size() const {return _idx_end-_idx_start;}

  /**returns a boolean telling if the search has to continue
   to the left (true) or to the right (false), by checking on
  which side of the plane the query falls*/
  __CUDA_EXPORT_INLINE__
  bool whichSide(const PointType& query) const {
    return _direction.dot(query-_mean)>0;
  }

  /** true if the node is a leaf
   */
  __CUDA_EXPORT_INLINE__
  bool isLeaf() const {
    return _idx_left<0 && _idx_right<0;
  }

  /**true if the node has a normal well defined*/
  __CUDA_EXPORT_INLINE__
  bool hasNormal() const {
    return isLeaf() && _direction.squaredNorm()>0;
  }
  
  /**returns the normal, if valid*/
  __CUDA_EXPORT_INLINE__
  PointType normal() const {
    if (! isLeaf())
      throw std::runtime_error("no leaf, no normal");
    return _direction;
  }

  /**returns the direction, if valid*/
  __CUDA_EXPORT_INLINE__
  PointType direction() const {
    if (isLeaf())
      throw std::runtime_error("is leaf, no direction");
    return _direction;
  }

  /**partitions the points in the range idx_start, idx_end
     in two contiguous sets.
     It returns the index of the separator of the partitions
     between start and end idx
   */
  size_t splitRange(PointType* _points) const;

  /**
     used internally on construction. It takes a policy that returns
     a kd node label, specifying the status of the node
     It returns true if the split should continue;
   */
  template <typename LabelPolicy_>
  inline bool label(const PointType* points,
                    const LabelPolicy_& policy);
  
  /**
     Internal constructor used to build the tree
     it recursively manipulates nodes
     points: the points
     nodes: the array of nodes where the recursively created children will be allocated
     idx:  the index of the next available node
     start and end range: the range in the points for this node
     policy: the policy used to control th construction
   */
  template <typename LabelPolicy_>
  KDNode_(PointType* points,
          KDNode* nodes,
          int& idx,
          size_t start_range, size_t end_range,
          const LabelPolicy_& policy);
    
  __CUDA_EXPORT_INLINE__ KDNode_(){}
};

/**
   Multiplication by an isometry. Comes in handy
 */
template <typename PointType_>
inline KDNode_<PointType_> operator*(const Eigen::Transform<typename PointType_::Scalar, PointType_::RowsAtCompileTime, Eigen::Isometry>& iso,
                                     const KDNode_<PointType_>& n) {
  KDNode_<PointType_> returned=n;
  returned._mean=iso*n._mean;
  returned._direction=iso.linear()*n._direction;
  return returned;
}
                              
/**
   stream
 */
template <typename PointType_>
std::ostream& operator << (std::ostream&, const KDNode_<PointType_>&);

