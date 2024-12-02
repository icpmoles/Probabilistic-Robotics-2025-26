#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/StdVector>
#include <Eigen/Eigenvalues>
#include <iostream>
#include "kd_node_.h"

/*
  KDTree that uses an array of nodes to store the items
 */
template <typename PointType_>
struct KDTree_{
  using PointType=PointType_;
  using KDNode=KDNode_<PointType>;
  static constexpr int Dim=PointType::RowsAtCompileTime;
  using Scalar=typename PointType::Scalar;
  using IsometryType=Eigen::Transform<Scalar, Dim, Eigen::Isometry>;
  
  PointType* _points_ptr=0; // array of points in the tree
  size_t _num_points=0;     // number of points
  KDNode* _nodes_ptr=0;     // array of nodes
  size_t _num_nodes=0;      // number of nodes

  // returns the index of the point in points_ptr that is closest to
  // thr query. Implemented only in cpu
  size_t searchFast(const PointType& v) const;

  // number of nodes
  inline size_t numNodes() const {return _num_nodes;}

  // visits a tree from the root (node 0) and returns
  // a permutation of the nodes that would arrange them
  // in a bf order
  std::vector<int> breadthFirstPermutation() const;

  // counts the nodes for which a predicate is true
  template <typename PredicateType_>
  size_t countNodes(const PredicateType_& predicate) const {
    size_t count=0;
    for (size_t i=0; i<_num_nodes; ++i)
      count+=predicate(_nodes_ptr[i]);
    return count;
  }

  // writes in dest the indices of the nodes for which the predicate is true
  // the buffer should be preallocated
  // returns the number of nodes for which predicate is true
  template <typename PredicateType_>
  size_t selectNodeIndices(size_t* dest_ptr, const PredicateType_& predicate) const {
    int count=0;
    for (size_t i=0; i<_num_nodes; ++i) {
      if (predicate(_nodes_ptr[i])) {
        dest_ptr[count]=i;
        ++count;
      }
    }
    return count;
  }

  // writes in dest a copy of the nodes for which the predicate is true
  // the buffer should be preallocated
  // returns the number of nodes for which predicate is true
  template <typename PredicateType_>
  size_t selectNodes(KDNode* dest_ptr, const PredicateType_& predicate) const {
    KDNode* dest_start=dest_ptr;
    for (size_t i=0; i<_num_nodes; ++i) {
      if (predicate(_nodes_ptr[i])) {
        *dest_ptr=_nodes_ptr[i];
        ++dest_ptr;
      }
    }
    return dest_ptr-dest_start;
  }

  // prints on the stream the nodes for which the predicate is true
  // before printing the node is transformed by iso
  template <typename PredicateType_>
  std::ostream& dumpSelectedNodes(std::ostream& os,
                                  const PredicateType_& predicate,
                                  const IsometryType& iso=IsometryType::Identity()) const {
    for (size_t i=0; i<_num_nodes; ++i) {
      const auto& n=_nodes_ptr[i];
      if (predicate(n))
        os << iso*n << std::endl;
    }
    return os;
  }

  // Manipulates the tree and suppresses all nodes
  // for which the predicate is NOT true
  // the structure is changed.

protected:
  template <typename PredicateType_>
  int prune(int idx, const PredicateType_& predicate) {
    using namespace std;
    if (! numNodes())
      return false;
    KDNode& n=_nodes_ptr[idx];
    if (n.isLeaf()) {
      if (predicate(n))
        return idx;
      else
        return -1;
    }
    if (n._idx_left>=0) {
      n._idx_left=prune(n._idx_left, predicate);
    }
    if (n._idx_right>=0) {
      n._idx_right=prune(n._idx_right, predicate);
    }
    if (n.isLeaf()){
      n._direction.setZero();
      return -1;
    } 
    return idx;
  }

};

