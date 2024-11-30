#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_.h"

template <typename TraitsType_>
KD_ICP_<TraitsType_>::~KD_ICP_(){}


template <typename TraitsType_>
bool KD_ICP_<TraitsType_>::oneRound() {
  using namespace std;
  buildQuadraticForm();
  // if not enough mesaurements complain
  int good_measurements=this->num_outliers+this->num_inliers;
  if (good_measurements<this->min_good_measurements) {
    cerr << "good: " << good_measurements << endl;
    return false;
  }
    
  // apply perturbation
  dx=(H+HessianType::Identity()*damping).ldlt().solve(- b);
  X=TraitsType::v2t(dx)*X;
  return true;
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
