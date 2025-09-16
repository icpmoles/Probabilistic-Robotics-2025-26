#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "get_time.h"

#include "kd_tree/kd_tree_predicates_.h"
#include "kd_tree/kd_tree_cpu_.h"
#include "kd_tree/count_leaf_policy_.h"


using PointType              = Eigen::Vector3f;
using KDNodeType             = KDNode_<PointType>;
using Scalar                 = typename PointType::Scalar;
using IsometryType           = Eigen::Matrix3f;
using PerturbationType       = Eigen::Vector3f;
using KDTreeCPUType          = KDTreeCPU_<PointType>;
using PointsVectorType       = std::vector<PointType>;
using NodesVectorType        = std::vector<KDNodeType>;

inline Eigen::Matrix3f v2r(const Eigen::Vector3f& dx) {
  Scalar qx=dx(0);
  Scalar qy=dx(1);
  Scalar qz=dx(2);
  Scalar qw=1;
  Scalar q_norm2=qx*qx+qy*qy+qz*qz;
  if (q_norm2<1e-6){
    qx=qy=qz=0;
    qw=1;
  } else if(q_norm2>1) {
    Scalar q_norm=sqrt(q_norm2);
    qx/=q_norm;
    qy/=q_norm; 
    qz/=q_norm;
    qw=0;
  } else {
    qw=sqrt(1-q_norm2);
  }
  const Eigen::Quaternion<Scalar> dq(qw, qx, qy, qz);
  return dq.toRotationMatrix();
}

inline Eigen::Matrix3f skew(const Eigen::Vector3f& v_) {
  Eigen::Matrix3f S;
  S << (0.), -v_[2], v_[1], v_[2], (0.), -v_[0], -v_[1], v_[0], (0.);
  return S;
}



struct StarCompass {
  Eigen::Matrix3f X;
  inline void errorAndJacobian(Eigen::Vector3f& e,
                               Eigen::Matrix3f& J,
                               const Eigen::Vector3f& f,
                               const Eigen::Vector3f& m){
    e=m-f;
    J=-2.f*skew(m);
  }
  
  KDTreeCPUType* fixed;
  KDTreeCPUType* moving;

  void oneRound() {
    num_kernelized=0;
    num_inliers=0;
    num_outliers=0;
    H.setZero();
    b.setZero();
    chi2=0;
    for (size_t i=0; i< moving->_num_points; ++i) {
      Eigen::Vector3f m=X*moving->_points_ptr[i];
      size_t f_idx=fixed->searchFast(m);
      const auto& f=fixed->_points_ptr[f_idx];
      Eigen::Vector3f e;
      Eigen::Matrix3f J;
      errorAndJacobian(e,J,f,m);
      float this_chi2=e.squaredNorm();
      if (this_chi2>outlier_threshold) {
        ++num_outliers;
        continue;
      }
      float scale=1;
      if (this_chi2>kernel_threshold) {
        scale=kernel_threshold/sqrt(this_chi2);
        ++num_kernelized;
      } else {
        ++num_inliers;
      }
      H.noalias()+=scale*J.transpose()*J;
      b.noalias()+=scale*J.transpose()*e;
      chi2+=this_chi2;
    }
    Eigen::Vector3f dx=H.ldlt().solve(-b);
    std::cerr << " dx: " << dx.transpose() << std::endl;
    std::cerr << " X: " << Eigen::Quaternionf(X).coeffs().transpose() << std::endl;
    X=v2r(dx)*X;
  }
  Eigen::Matrix3f H;
  Eigen::Vector3f b;
  float chi2;
  float kernel_threshold=0.01;
  float outlier_threshold=0.2;
  int num_inliers;
  int num_kernelized;
  int num_outliers;
};
  
int main(int argc, char** argv) {
  using namespace std;
  int max_points_in_leaf=4;
  int num_points=100;
  PointsVectorType fixed_container;
  IsLeafPredicate_<KDNodeType> isLeaf;
  CountLeafPolicy_<KDNodeType> count_policy;
  count_policy.max_points=max_points_in_leaf;

  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  fixed_container.resize(num_points);
  for (auto& p: fixed_container) {
    p=PointType::Random();
    p.normalize();
  }
  cerr << "num_points: " << fixed_container.size() << endl;
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "build_tree (fixed)" << endl;
  t_start=getTime();
  KDTreeCPUType fixed_tree_cpu(fixed_container, count_policy);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;

  
  cerr << "pruning (fixed)" << endl;
  fixed_tree_cpu.prune(isLeaf);
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  
  PerturbationType x_gt;
  x_gt << 0.1, 0.1, 0.1;
  
  IsometryType X_gt=v2r(x_gt);
  IsometryType inv_X_gt=X_gt.transpose();
  
  PointsVectorType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }

  cerr << "transform[gt]: " << endl << X_gt.matrix() << endl;
  cerr << "build_tree (moving)" << endl;
  t_start=getTime();
  KDTreeCPUType moving_tree_cpu(moving_container, count_policy);
  cerr << "time: " << getTime()-t_start << endl;
 
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;

  cerr << "pruning (moving)" << endl;
  moving_tree_cpu.prune(isLeaf);
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;
  
  StarCompass compass;
  compass.moving=&moving_tree_cpu;
  compass.fixed=&fixed_tree_cpu;
  compass.X.setIdentity();
  while (1) {
    char c;
    cin >> c;
    compass.oneRound();
    cerr << "inliers: " << compass.num_inliers
         << " outliers: " << compass.num_outliers
         << " kernelized: " << compass.num_kernelized
         << " chi2: " << compass.chi2 << endl;
  }
  
}
