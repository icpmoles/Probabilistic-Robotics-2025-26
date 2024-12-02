#pragma once
#include "kd_tree_.h"

/**
   kd tree cpu class.
   In this implementation the tree can be buil from points only in CPU and then copied on GPU.
   The CPU tree has a storage for the nodes as std::vector, and stores a reference to the points
 */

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

  /**constructs a tree from an array of points based on the policy*/
  template <typename PolicyType_>
  KDTreeCPU_(PointsVectorType& points,
             const PolicyType_& policy):
    _points_storage(points){
    this->_points_ptr=&_points_storage[0];
    this->_num_points=_points_storage.size();
    _nodes_storage.resize(_points_storage.size());
    this->_nodes_ptr=&_nodes_storage[0];
    int idx=0;
    _nodes_storage[0]=KDNode(this->_points_ptr, this->_nodes_ptr, idx, 0, this->_num_points, policy);
    _nodes_storage.resize(idx+1);
    this->_nodes_ptr=&_nodes_storage[0];
    this->_num_nodes=_nodes_storage.size();
  }

  /**applies a permutation to the nodes
     perm[i]=j means that after applying the permutation
     the node at pos[i] will be the one that before was at position j
   */
  void applyPermutation(const std::vector<int>& permutation);

  /**
     applies a pruning predicate that asserts only for the leaves to be retained
     and suppresses all nodes that lead to a bad subtree.
     The resulting tree is smaller or equal to the original one
   */
  template <typename PredicateType_>
  int prune(const PredicateType_& predicate) {
    if (! this->numNodes())
      return 0;
    int new_root=KDTree_<PointType_>::prune(0, predicate);
    if (new_root<0) {
      this->_num_nodes=0;
      _nodes_storage.clear();
      this->_nodes_ptr=0;
    }
    
    auto perm=this->breadthFirstPermutation();
    applyPermutation(perm);
    return perm.size();
  }

};
