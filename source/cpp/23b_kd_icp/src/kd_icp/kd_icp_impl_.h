#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_.h"


template <typename TraitsType_>
void KD_ICP_<TraitsType_>::dumpNodes(std::ostream& os,
                                     const KDNodeType* const* nodes,
                                     size_t num_nodes,
                                     const IsometryType& iso) {
  const KDNodeType* const *aux=nodes;
  const KDNodeType* const *end=aux+num_nodes;
  for (const KDNodeType* const *aux=nodes; aux<nodes+num_nodes; ++aux) {
    const auto& l=**aux;
    os << (iso*l._mean).transpose() << " "
       << (iso.linear()*l._direction).transpose() << std::endl;
  }
}
