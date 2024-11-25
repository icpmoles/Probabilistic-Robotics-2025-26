#pragma once
#include <Eigen/Core>
#include <Eigen/StdVector>
#include <Eigen/Eigenvalues>
#include <iostream>
#include "kd_node_.h"
/*
  class that stores the stuff in a vector (will b cuda compliant)
 */
template <typename PointType_>
struct KDTree_{
  using PointType=PointType_;
  using KDNode=KDNode_<PointType>;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using Scalar=typename PointType::Scalar;

  PointType* _points_ptr;
  size_t _num_points;
  KDNode* _nodes_ptr;
  size_t _num_nodes;

  using PointsVectorType=std::vector<PointType_>;
  using NodesVectorType=std::vector<KDNode>;
    
  PointsVectorType& _points;
  NodesVectorType _nodes;
  size_t searchFast(const PointType& v) const;
  inline size_t numNodes() const {return _nodes.size();}

  KDTree_(PointsVectorType& points,
          int min_points=5, int max_points=10, float min_eigenvalue=1e-3, float normal_eigenratio=1e-2):
    _points(points){
    _points_ptr=&points[0];
    _num_points=points.size();
    _nodes.resize(points.size());
    int idx=0;
    _nodes[0]=KDNode(&_points[0], &_nodes[0], idx, 0, _points.size(), min_points, max_points, min_eigenvalue, normal_eigenratio);
    _nodes.resize(idx+1);
    _nodes_ptr=&_nodes[0];
    _num_nodes=_nodes.size();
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
