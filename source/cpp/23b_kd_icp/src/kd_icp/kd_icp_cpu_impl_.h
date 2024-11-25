#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_cpu_.h"

using namespace std;

template <typename TraitsType_>
void KD_ICP_CPU_<TraitsType_>::setMoving(const typename TraitsType_::KDTreeType& moving) {
  this->moving_tree=&moving;
  this->moving_tree->selectNodes(moving_leaves_storage, IsGoodLeafPredicate<KDNodeType>(this->min_points_in_leaf));
  this->moving_leaves=&moving_leaves_storage[0];
  this->num_moving_leaves=moving_leaves_storage.size();
}

template <typename TraitsType_>
void KD_ICP_CPU_<TraitsType_>::setFixed(const KDTreeType& fixed) {
  this->fixed_tree=&fixed;
}

template <typename TraitsType_>
bool KD_ICP_CPU_<TraitsType_>::oneRound() {
  using namespace std;
  this->H.setZero();
  this->b.setZero();
  this->num_inliers=0;
  this->num_outliers=0;
  this->num_bad=0;
  this->num_err_normal=0;
  this->num_err_fn=0;
  this->chi2=0;
  IsGoodLeafPredicate<KDNodeType> isGoodLeaf(this->min_points_in_leaf);
  for (const KDNodeType* mov=this->moving_leaves;
       mov<this->moving_leaves+this->num_moving_leaves; ++mov) {
    const auto& moving_leaf=*mov;
    // compute mean and normal of moving in frame of fixed by applyin X
    auto p_moving=this->X*moving_leaf._mean;
    auto n_moving=this->X.linear()*moving_leaf._direction;

    // search in the tree a leave matching the query
    int aux_idx=0;
    while (! this->fixed_tree->_nodes_ptr[aux_idx].isLeaf()) {
      const auto& aux=this->fixed_tree->_nodes_ptr[aux_idx];
      aux_idx = aux.whichSide(p_moving) ? aux._idx_left : aux._idx_right;
    }
    const auto& aux=this->fixed_tree->_nodes_ptr[aux_idx];
    if (! isGoodLeaf(aux)) {
      ++this->num_bad;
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
        ++this->num_err_normal;
      if (result==-2)
        ++this->num_err_fn;
      continue;
    }

    //kernel machinery and inlier count
    Scalar enorm=fabs(e);
    this->chi2+=e*e;
    Scalar gamma=1;
    
    if (this->chi2>this->kernel_threshold) {
      ++ this->num_outliers;
      gamma=sqrt(this->kernel_threshold/this->chi2);
    }  else {
      ++ this->num_inliers;
    }
    //assemble linear system
    this->H+=gamma*J.transpose()*J;
    this->b+=gamma*J.transpose()*e;
  }
    
  // if not enough mesaurements complain
  int good_measurements=this->num_outliers+this->num_inliers;
  if (good_measurements<this->min_good_measurements) {
    cerr << "good: " << good_measurements << endl;
    return false;
  }
    
  // apply perturbation
  this->dx=(this->H+HessianType::Identity()*this->damping).ldlt().solve(- this->b);
  this->X=TraitsType::v2t(this->dx)*this->X;
  return true;
}
