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

template <typename TraitsType_>
std::ostream& KD_ICP_<TraitsType_>::printStatus(std::ostream& os) {
  using namespace std;
  
  os << "chi2:        " << chi2 << endl;
  os << "num_inliers: " << num_inliers<< endl;
  os << "num_outliers: " << num_outliers<< endl;
  os << "num_bad: " << num_bad<< endl;
  os << "num_err_normal: " << num_err_normal<< endl;
  os << "num_err_fn: " << num_err_fn<< endl;
  os << "H: " << endl << H << endl;
  os << "b: " << b.transpose() << endl;
  os << "dx: " << dx.transpose() << endl;
  return os;
}
