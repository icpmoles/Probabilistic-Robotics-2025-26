#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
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
  using IsometryType=Eigen::Transform<Scalar, Dim, Eigen::Isometry>;
  PointType* _points_ptr=0;
  size_t _num_points=0;
  KDNode* _nodes_ptr=0;
  size_t _num_nodes=0;


  size_t searchFast(const PointType& v) const;
  
  inline size_t numNodes() const {return _num_nodes;}
      
  std::vector<size_t> breadthFirstPermutation() const;

  template <typename PredicateType_>
  size_t countNodes(const PredicateType_& predicate) const {
    size_t count=0;
    for (size_t i=0; i<_num_nodes; ++i)
      count+=predicate(_nodes_ptr[i]);
    return count;
  }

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
};

