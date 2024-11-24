#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_.h"

using namespace std;

template <typename TraitsType_>
void KD_ICP_<TraitsType_>::setMoving(const typename TraitsType_::KDTreeType& moving) {
  moving_tree=&moving;
  moving_tree->selectNodeIndices(moving_leaves_indices, IsGoodLeafPredicate<KDNodeType>(min_points_in_leaf));
}

template <typename TraitsType_>
void KD_ICP_<TraitsType_>::setFixed(const KDTreeType& fixed) {
  fixed_tree=&fixed;
}

template <typename TraitsType_>
bool KD_ICP_<TraitsType_>::oneRound() {
  using namespace std;
  H.setZero();
  b.setZero();
  num_inliers=0;
  num_outliers=0;
  num_bad=0;
  num_err_normal=0;
  num_err_fn=0;
  chi2=0;
  IsGoodLeafPredicate<KDNodeType> isGoodLeaf(min_points_in_leaf);
  for (const auto moving_leaf_idx: moving_leaves_indices) {
    const auto& moving_leaf=moving_tree->_nodes[moving_leaf_idx];
    // compute mean and normal of moving in frame of fixed by applyin X
    auto p_moving=X*moving_leaf._mean;
    auto n_moving=X.linear()*moving_leaf._direction;

    // search in the tree a leave matching the query
    int aux_idx=0;
    while (! fixed_tree->_nodes[aux_idx].isLeaf()) {
      const auto& aux=fixed_tree->_nodes[aux_idx];
      aux_idx = aux.whichSide(p_moving) ? aux._idx_left : aux._idx_right;
    }
    const auto& aux=fixed_tree->_nodes[aux_idx];
    if (! isGoodLeaf(aux)) {
      ++num_bad;
      continue;
    }
    // extract mean and normal (cosmesis)
    const auto& p_fixed=aux._mean;
    const auto& n_fixed=aux._direction;

    // compute error and jacobian
    Scalar e;
    JacobianType J;
    int result=TraitsType::errorAndJacobian(e,J, p_fixed, n_fixed, p_moving, n_moving);
    if (result) {
      if (result==-1)
        ++num_err_normal;
      if (result==-2)
        ++num_err_fn;
      continue;
    }

    //kernel machinery and inlier count
    Scalar enorm=fabs(e);
    chi2+=e*e;
    Scalar gamma=1;
    
    if (chi2>kernel_threshold) {
      ++ num_outliers;
      gamma=sqrt(kernel_threshold/chi2);
    }  else {
      ++ num_inliers;
    }
    //assemble linear system
    H+=gamma*J.transpose()*J;
    b+=gamma*J.transpose()*e;
  }
    
  // if not enough mesaurements complain
  int good_measurements=num_outliers+num_inliers;
  if (good_measurements<min_good_measurements) {
    cerr << "good: " << good_measurements << endl;
    return false;
  }
    
  // apply perturbation
  dx=(H+HessianType::Identity()*damping).ldlt().solve(-b);
  X=TraitsType::v2t(dx)*X;
  return true;
}


template <typename TraitsType_>
void KD_ICP_<TraitsType_>::dumpSelectedNodes(std::ostream& os,
                                             const KDTreeType& tree,
                                             const std::vector<size_t>& selection,
                                             const IsometryType& iso) {
  for (const auto s: selection) {
    const auto& l=tree._nodes[s];
    os << (iso*l._mean).transpose() << " "
       << (iso.linear()*l._direction).transpose() << std::endl;
  }
}
