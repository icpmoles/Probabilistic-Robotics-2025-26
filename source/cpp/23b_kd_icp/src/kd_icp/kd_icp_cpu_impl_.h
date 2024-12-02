#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_cpu_.h"
#include "kd_tree/kahan_adder.h"

using namespace std;

template <typename TraitsType_>
void KD_ICP_CPU_<TraitsType_>::setMoving(const KDTreeType& moving) {
  this->moving_tree=&moving;
  this->moving_tree->selectNodes(moving_leaves_storage, IsLeafPredicate_<KDNodeType>());
  this->moving_leaves=&moving_leaves_storage[0];
  this->num_moving_leaves=moving_leaves_storage.size();
}

template <typename TraitsType_>
void KD_ICP_CPU_<TraitsType_>::setFixed(const KDTreeType& fixed) {
  this->fixed_tree=&fixed;
}

template <typename TraitsType_>
void KD_ICP_CPU_<TraitsType_>::buildQuadraticForm() {
  using namespace std;
  KahanAdder_<typename TraitsType::CoefficientType> b_adder;
  KahanAdder_<typename TraitsType::HessianType> H_adder;
  KahanAdder_<typename TraitsType::Scalar> chi_adder;
  b_adder.reset();
  H_adder.reset();
  chi_adder.reset();

  this->num_inliers=0;
  this->num_outliers=0;
  this->num_bad=0;
  this->num_err_normal=0;
  this->num_err_fn=0;
  for (const KDNodeType* mov=this->moving_leaves;
       mov<this->moving_leaves+this->num_moving_leaves; ++mov) {
    const auto& moving_leaf=*mov;
    // compute mean and normal of moving in frame of fixed by applyin X
    auto p_moving=this->X*moving_leaf._mean;
    auto n_moving=this->X.linear()*moving_leaf._direction;

    // search in the tree a leave matching the query
    int aux_idx=0;
    while (aux_idx>=0 && ! this->fixed_tree->_nodes_ptr[aux_idx].isLeaf()) {
      const auto& aux=this->fixed_tree->_nodes_ptr[aux_idx];
      aux_idx = aux.whichSide(p_moving) ? aux._idx_left : aux._idx_right;
    }
    if (aux_idx<0) {
      ++this->num_bad;
      continue;
    }
    const auto& aux=this->fixed_tree->_nodes_ptr[aux_idx];
    // if (aux._direction.squaredNorm()<1e-3) {
    //   throw std::runtime_error("please prune the bad leaves from the tree before calling icp");
    //   ++this->num_bad;
    //   continue;
    // }
    // extract mean and normal (cosmesis)
    const auto& p_fixed=aux._mean;
    const auto& n_fixed=aux._direction;

    // compute error and jacobian
    Scalar e;
    JacobianType J;
    int result=TraitsType::errorAndJacobian(e,J, p_fixed, n_fixed, p_moving, n_moving, this->min_normal_cos, this->max_error);
    if (result) {
      if (result==-1)
        ++this->num_err_normal;
      if (result==-2)
        ++this->num_err_fn;
      continue;
    }

    Scalar current_chi2=e*e;
    chi_adder.add(current_chi2);

    Scalar gamma=1;
    if (current_chi2>this->kernel_threshold) {
      ++ this->num_outliers;
      gamma=sqrt(this->kernel_threshold/current_chi2);
    }  else {
      ++ this->num_inliers;
    }
    H_adder.add(gamma*J.transpose()*J);
    b_adder.add(gamma*J.transpose()*e);
  }
  this->H=H_adder.sum();
  this->b=b_adder.sum();
  this->chi2=chi_adder.sum();
}

