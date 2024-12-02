#pragma once
#include "kd_tree/flat_leaf_policy_.h"

// common header used in the tests
// it extract the types from the traits
// before including this header be sure to do
//    using TraitsType=KD_ICP_2D_Traits
// or
//    using TraitsType=KD_ICP_3D_Traits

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

// generates a random scene  with lines (2d) or plane (3d)
void generateScene(PointsVectorType& dest,
                   Scalar range,
                   Scalar resolution,
                   int num_items);

// gnuplot command (defined in specific typedefs)
extern const char* DUMP_STRING;

// produces gnuplot output, and shows only the good leaves as vectors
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
