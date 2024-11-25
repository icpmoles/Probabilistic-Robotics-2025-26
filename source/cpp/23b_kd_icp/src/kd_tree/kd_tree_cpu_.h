#pragma once
#include "kd_tree_.h"

template <typename KDTreeType_>
struct KDTreeCPU_: public KDTreeType_{
  using KDTreeType = KDTreeType_;
  using PointType  = typename KDTreeType::PointType;
  using KDNode     = typename KDTreeType::KDNode;
  using Scalar     = typename KDTreeType::Scalar;
  static constexpr int Dim=PointType::RowsAtCompileTime;

  using PointsVectorType=std::vector<PointType>;
  using NodesVectorType=std::vector<KDNode>;
  PointsVectorType& _points;
  NodesVectorType _nodes;

  template <typename PredicateType_>
  void selectNodeIndices(std::vector<size_t>& dest, const PredicateType_& predicate) const {
    dest.resize(KDTreeType_::numNodes());
    size_t count=KDTreeType::selectNodeIndices(&dest[0], predicate);
    dest.resize(count);
  }

  template <typename PredicateType_>
  void selectNodes(std::vector<KDNode*>& dest, const PredicateType_& predicate) const {
    dest.resize(KDTreeType_::numNodes());
    size_t count=KDTreeType::selectNodes(&dest[0], predicate);
    dest.resize(count);
  }
  
  KDTreeCPU_(PointsVectorType& points,
          int min_points=5, int max_points=10, float min_eigenvalue=1e-3, float normal_eigenratio=1e-2):
    _points(points){
    this->_points_ptr=&points[0];
    this->_num_points=points.size();
    _nodes.resize(points.size());
    this->_nodes_ptr=&_nodes[0];
    int idx=0;
    _nodes[0]=KDNode(this->_points_ptr, this->_nodes_ptr, idx, 0, _points.size(), min_points, max_points, min_eigenvalue, normal_eigenratio);
    _nodes.resize(idx+1);
    this->_nodes_ptr=&_nodes[0];
    this->_num_nodes=_nodes.size();
  }

};
