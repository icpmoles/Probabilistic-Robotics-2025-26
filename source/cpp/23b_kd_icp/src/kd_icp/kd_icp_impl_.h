#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_.h"


template <typename TraitsType_>
void KD_ICP_<TraitsType_>::dumpNodes(std::ostream& os,
                                     const KDNodeType* nodes,
                                     size_t num_nodes,
                                     const IsometryType& iso) {
  for (const KDNodeType* aux=nodes; aux<nodes+num_nodes; ++aux) {
    const auto& l=*aux;
    os << (iso*l._mean).transpose() << " "
       << (iso.linear()*l._direction).transpose() << std::endl;
  }
}
