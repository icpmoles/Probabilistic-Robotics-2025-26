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
    moving.getLeaves(output_iterator, true);
    cerr << "leaves: " << moving_leaves.size() << endl;
  }

  void KD_ICP_3D::setFixed(const KDType& fixed) {
    fixed_tree=&fixed;
  }

  // error function
  // (dq*p_m+dt-p_f).dot(dq*n_m+n_f)
  // the derivative of dq*p, evaluated at dq=0 is -2*skew(p)
  bool KD_ICP_3D::errorAndJacobian(Scalar& error,
                                   Eigen::Matrix<Scalar,1,6>& J,
                                   const PointType& p_fixed,
                                   const PointType& n_fixed,
                                   const PointType& p_moving,
                                   const PointType& n_moving) const {
    
    if (n_fixed.dot(n_moving)<min_normal_cos) {
      return false;
    }
    error=(p_moving-p_fixed).dot(n_moving+n_fixed);
    if (fabs(error>max_error)) {
      //cerr << "err_fail " << error << endl;
      return false;
    }
    J.block<1,3>(0,0)=(n_moving+n_fixed).transpose();
    J.block<1,3>(0,3)=2*(p_moving.cross(n_fixed)-n_moving.cross(p_fixed)).transpose();
    return true;
  }

  bool KD_ICP_3D::oneRound() {
    H.setZero();
    b.setZero();
    num_inliers=0;
    num_outliers=0;
    num_misses=0;
    chi2=0;
    for (const auto moving_leaf: moving_leaves) {
      
      // compute mean and normal of moving in frame of fixed by applyin X
      auto p_moving=X*moving_leaf->_mean;
      auto n_moving=X.linear()*moving_leaf->_normal;

      // search in the tree a leave matching the query
      const KDType* aux=fixed_tree;
      while (! aux->isLeaf()) {
        aux = aux->whichSide(p_moving) ? aux->_left.get() : aux->_right.get();
      }
      if (! aux->hasNormal()) {
        ++num_misses;
        continue;
      }
      // extract mean and normal (cosmesis)
      const auto& p_fixed=aux->_mean;
      const auto& n_fixed=aux->_normal;
      // cerr << "q: " << p_moving.transpose() << " h:" << p_fixed.transpose() << endl;
      // cerr << "nq: " << n_moving.transpose() << " nh:" << n_fixed.transpose() << endl;

      // compute error and jacobian
      Scalar e;
      JacobianType J;
      bool result=errorAndJacobian(e,J, p_fixed, n_fixed, p_moving, n_moving);
      if (! result) {
        ++num_misses;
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
    //cerr << "H:"  << endl << H << endl;
    //cerr << "b:"  << endl << b.transpose() << endl;
    dx=(H+HessianType::Identity()*damping).ldlt().solve(-b);
    //cerr << "dx: " << dx.transpose() << endl;
    X=v2t<Scalar>(dx)*X;
    return true;
  }

  void dumpNodes(std::ostream& os,
                 const NodesContainerType& leaves,
                 const IsometryType& iso) {
    for (const auto l: leaves) {
      os << (iso*l->_mean).transpose() << " "
         << (iso.linear()*l->_normal).transpose() << " "
         << (iso.linear()*l->_direction).transpose() << std::endl;
    }
  }
}
