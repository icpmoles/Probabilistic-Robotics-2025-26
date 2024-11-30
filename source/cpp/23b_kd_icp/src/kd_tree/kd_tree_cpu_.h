#pragma once
#include "kd_tree_.h"

template <typename PointType_>
struct KDTreeCPU_: public KDTree_<PointType_>{
  using PointType  = PointType_;
  using KDTreeType = KDTree_<PointType>;
  using KDNode     = KDNode_<PointType>;
  using Scalar     = typename PointType::Scalar;
  static constexpr int Dim=PointType::RowsAtCompileTime;

  using PointsVectorType=std::vector<PointType>;
  using NodesVectorType=std::vector<KDNode>;
  PointsVectorType& _points_storage;
  NodesVectorType _nodes_storage;

  template <typename PredicateType_>
  void selectNodeIndices(std::vector<size_t>& dest, const PredicateType_& predicate) const {
    dest.resize(KDTreeType::numNodes());
    size_t count=KDTreeType::selectNodeIndices(&dest[0], predicate);
    dest.resize(count);
  }

  template <typename PredicateType_>
  void selectNodes(std::vector<KDNode>& dest, const PredicateType_& predicate) const {
    dest.resize(KDTreeType::numNodes());
    size_t count=KDTreeType::selectNodes(&dest[0], predicate);
    dest.resize(count);
  }
  
  KDTreeCPU_(PointsVectorType& points,
             int min_points=5,
             int max_points=10,
             float min_eigenvalue=1e-3,
             float normal_eigenratio=1e-2):
    _points_storage(points){
    this->_points_ptr=&_points_storage[0];
    this->_num_points=_points_storage.size();
    _nodes_storage.resize(_points_storage.size());
    this->_nodes_ptr=&_nodes_storage[0];
    int idx=0;
    _nodes_storage[0]=KDNode(this->_points_ptr, this->_nodes_ptr, idx, 0, this->_num_points, min_points, max_points, min_eigenvalue, normal_eigenratio);
    _nodes_storage.resize(idx+1);
    this->_nodes_ptr=&_nodes_storage[0];
    this->_num_nodes=_nodes_storage.size();
  }
  
  void applyPermutation(const std::vector<size_t>& permutation);
};
