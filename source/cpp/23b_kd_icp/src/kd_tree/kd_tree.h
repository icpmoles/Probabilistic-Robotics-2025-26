#pragma once
#include <Eigen/Core>
#include <Eigen/StdVector>
#include <Eigen/Eigenvalues>
#include <iostream>

/*
  class that stores the stuff in a vector (will b cuda compliant)
 */
template <typename PointType_>
struct KDTree_{
  using PointType=PointType_;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using Scalar=typename PointType::Scalar;
  using PointsVectorType=std::vector<PointType_>;

  PointsVectorType& _points;

  // this one here is flattened and ready for CUDA
  struct KDNode{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    using KDTree = KDTree_<PointType>;
    using Scalar=typename PointType_::Scalar;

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
    
    KDNode(PointType* points,
           KDNode* nodes,
           int& idx,
           size_t start_range, size_t end_range,
           int min_points, int max_points,
           float min_eigenvalue, float normal_eigenratio);
    
    KDNode(){}
  };

  using NodesVectorType=std::vector<KDNode>;

  NodesVectorType _nodes;
  
  size_t searchFast(const PointType& v) const;
  inline size_t numNodes() const {return _nodes.size();}

  KDTree_(PointsVectorType& points,
          int min_points=5, int max_points=10, float min_eigenvalue=1e-3, float normal_eigenratio=1e-2):
    _points(points){
    _nodes.resize(points.size());
    int idx=0;
    _nodes[0]=KDNode(&_points[0], &_nodes[0], idx, 0, _points.size(), min_points, max_points, min_eigenvalue, normal_eigenratio);
    _nodes.resize(idx+1);
  }
      
  template <typename PredicateType_>
  size_t countNodes(const PredicateType_& predicate) const {
    size_t count=0;
    for (const auto& n: _nodes) {
      if (predicate(n))
        ++count;
    }
    return count;
  }

  template <typename PredicateType_>
  void selectNodeIndices(std::vector<size_t>& dest, const PredicateType_& predicate) const {
    dest.reserve(numNodes());
    dest.clear();
    for (size_t i=0; i<_nodes.size(); ++i) {
      if (predicate(_nodes[i])) {
        dest.push_back(i);
      }
    }
  }

};
