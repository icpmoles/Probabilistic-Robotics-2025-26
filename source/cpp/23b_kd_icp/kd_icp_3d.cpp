#include <Eigen/Cholesky>
#include <iterator>
#include <iostream>
#include "kd_icp_3d.h"
#include "v2t.h"

namespace kd_icp_3d {

  using namespace std;

  void KD_ICP_3D::setMoving(const KDType& moving) {
    moving_leaves.clear();
    auto output_iterator=std::back_inserter(moving_leaves);
    moving.getNodes(output_iterator, IsGoodLeafPredicate(min_points_in_leaf));
  }

  void KD_ICP_3D::setFixed(const KDType& fixed) {
    fixed_tree=&fixed;
  }

  // error function
  // (dq*p_m+dt-p_f).dot(dq*n_m+n_f)
  // the derivative of dq*p, evaluated at dq=0 is -2*skew(p)
  // returns
  //  0: ok
  // -1: normals too different
  // -2: error too large
  int KD_ICP_3D::errorAndJacobian(Scalar& error,
                                   Eigen::Matrix<Scalar,1,6>& J,
                                   const PointType& p_fixed,
                                   const PointType& n_fixed,
                                   const PointType& p_moving,
                                   const PointType& n_moving) const {
    
    if (n_fixed.dot(n_moving)<min_normal_cos) {
      return -1;
    }
    error=(p_moving-p_fixed).dot(n_moving+n_fixed);
    if (fabs(error>max_error)) {
      return -2;
    }
    J.block<1,3>(0,0)=(n_moving+n_fixed).transpose();
    J.block<1,3>(0,3)=2*(p_moving.cross(n_fixed)-n_moving.cross(p_fixed)).transpose();
    return 0;
  }

  bool KD_ICP_3D::oneRound() {
    H.setZero();
    b.setZero();
    num_inliers=0;
    num_outliers=0;
    num_bad=0;
    num_err_normal=0;
    num_err_fn=0;
    chi2=0;
    IsGoodLeafPredicate isGoodLeaf(min_points_in_leaf);
    for (const auto moving_leaf: moving_leaves) {
      
      // compute mean and normal of moving in frame of fixed by applyin X
      auto p_moving=X*moving_leaf->_mean;
      auto n_moving=X.linear()*moving_leaf->_direction;

      // search in the tree a leave matching the query
      const KDType* aux=fixed_tree;
      while (! aux->isLeaf()) {
        aux = aux->whichSide(p_moving) ? aux->_left.get() : aux->_right.get();
      }
      if (! isGoodLeaf(*aux)) {
        ++num_bad;
        continue;
      }
      // extract mean and normal (cosmesis)
      const auto& p_fixed=aux->_mean;
      const auto& n_fixed=aux->_direction;

      // compute error and jacobian
      Scalar e;
      JacobianType J;
      int result=errorAndJacobian(e,J, p_fixed, n_fixed, p_moving, n_moving);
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
    X=v2t<Scalar>(dx)*X;
    return true;
  }

  void dumpNodes(std::ostream& os,
                 const NodesContainerType& leaves,
                 const IsometryType& iso) {
    for (const auto l: leaves) {
      os << (iso*l->_mean).transpose() << " "
         << (iso.linear()*l->_direction).transpose() << endl;
    }
  }
}
