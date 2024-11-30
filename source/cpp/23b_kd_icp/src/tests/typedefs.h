#pragma once
#include "kd_tree/flat_leaf_policy_.h"

using PointType              = typename TraitsType::PointType;
using KDNodeType             = typename TraitsType::KDNodeType;
using Scalar                 = typename TraitsType::Scalar;
using IsometryType           = typename TraitsType::IsometryType;
using PerturbationType       = typename TraitsType::PerturbationType;
using ICPCPUType             = KD_ICP_CPU_<TraitsType>;
using ICPCUDAType            = KD_ICP_CUDA_<TraitsType>;
using KDTreeCPUType          = typename ICPCPUType::KDTreeType;
using KDTreeCUDAType         = typename ICPCUDAType::KDTreeType;
using PointsVectorType       = std::vector<PointType>;
using NodesVectorType        = std::vector<KDNodeType>;

void generateScene(PointsVectorType& dest,
                   Scalar range,
                   Scalar resolution,
                   int num_items);

extern const char* DUMP_STRING;

template <typename PredicateType>
void dumpGnuplot(const KDTreeCPUType& fixed_tree,
                 const KDTreeCPUType& moving_tree,
                 const PredicateType& predicate,
                 const IsometryType& X=IsometryType::Identity()) {
  using namespace std;
  cout << DUMP_STRING << endl;
  fixed_tree.dumpSelectedNodes(cout, predicate);
  cout << "e" << endl;
  moving_tree.dumpSelectedNodes(cout, predicate, X);
  cout << "e" << endl;
}
