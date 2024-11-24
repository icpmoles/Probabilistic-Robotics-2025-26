#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "3d/kd_icp_3d.h"

using namespace std;

using TraitsType          = KD_ICP_3D_Traits;
using PointType              = typename TraitsType::PointType;
using KDTreeType             = typename TraitsType::KDTreeType;
using KDNodeType             = typename TraitsType::KDNodeType;
using PointsVectorType       = typename TraitsType::PointsVectorType;
using NodesVectorType        = typename TraitsType::NodesVectorType;
using Scalar                 = typename TraitsType::Scalar;
using IsometryType           = typename TraitsType::IsometryType;
using PerturbationType       = typename TraitsType::PerturbationType;
using NodesPtrContainerType  = typename TraitsType::NodesPtrContainerType;

double getTime() {
  struct timeval tv;
  gettimeofday(&tv, 0);
  return (double)tv.tv_sec*1000.f+(double)tv.tv_usec*1e-3;
}


void addSquare(PointsVectorType& dest,
               Scalar resolution,
               Scalar width,
               IsometryType origin) {
  size_t num_points=(width*width)/(resolution*resolution);
  size_t k=dest.size();
  dest.resize(dest.size()+num_points);
  for (;k<dest.size();++k) {
    PointType p=PointType::Random()*width;
    p.z()=0;
    dest[k]=origin*p;
  }
}

void generateScene(PointsVectorType& dest,
                   Scalar range,
                   Scalar resolution,
                   int num_planes) {
  for (int i=0; i<num_planes; ++i){
    Scalar plane_side=range*0.3;
    PerturbationType pert=PerturbationType::Random();
    pert.head<3>()*=range;
    pert.tail<3>().normalize();
    pert.tail<3>()*=drand48();
    IsometryType iso=TraitsType::v2t(pert);
    //cerr << "iso: " << endl << iso.matrix() << endl;
    addSquare(dest, resolution, plane_side, iso);
  }
}

void dumpGnuplot(const KDTreeType& fixed,
                 const std::vector<size_t> fixed_good_leaves,
                 const KDTreeType& moving,
                 const std::vector<size_t> moving_good_leaves,
                 const IsometryType& X) {
  cout << "set view equal xyz" << endl;
  cout << "splot '-' with vectors title \"fixed\", '-' with vectors title \"moving\"" << endl;
  KD_ICP_3D::dumpSelectedNodes(cout, fixed, fixed_good_leaves);
  cout << "e" << endl;
  KD_ICP_3D::dumpSelectedNodes(cout, moving, moving_good_leaves, X);
  cout << "e" << endl;
  cout << endl;
}


int main(int argc, char** argv) {
  using namespace std;
  bool dump_gnuplot=argc>1;
  if (! dump_gnuplot) {
    cerr << "usage: " << argv[0] << " -gnu | gnuplot" << endl;
    cerr << "or nothing if you want to see it Scalaring" << endl;
  }
  size_t n_planes=8;
  Scalar resolution=0.1;
  Scalar range=20.f;
  Scalar plane_width=5.f;
  PointsVectorType fixed_container;
  int min_points=10;
  
  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  generateScene(fixed_container, range, resolution, n_planes);
  cerr << "num_points: " << fixed_container.size() << endl;
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "build_tree (fixed)" << endl;
  t_start=getTime();
  KDTreeType fixed_tree(fixed_container);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree.countNodes(IsLeafPredicate<KDNodeType>()) << endl;
  cerr << "bad_leaves: " << fixed_tree.countNodes(IsBadLeafPredicate<KDNodeType>(min_points)) << endl;
  cerr << "good_leaves: " << fixed_tree.countNodes(IsGoodLeafPredicate<KDNodeType>(min_points))<< endl;

  PerturbationType x_gt;
  x_gt << 1, 2, 1, 0.0, 0.3, 0.1;
  //x_gt.setZero();
  
  IsometryType X_gt=TraitsType::v2t(x_gt);
  IsometryType inv_X_gt=X_gt.inverse();
  
  PointsVectorType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }
  cerr << "transform[gt]: " << endl << X_gt.matrix() << endl;
  cerr << "build_tree (moving)" << endl;
  t_start=getTime();
  KDTreeType moving_tree(moving_container);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << moving_tree.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree.countNodes(IsLeafPredicate<KDNodeType>()) << endl;
  cerr << "bad_leaves: " << moving_tree.countNodes(IsBadLeafPredicate<KDNodeType>(min_points)) << endl;
  cerr << "good_leaves: " << moving_tree.countNodes(IsGoodLeafPredicate<KDNodeType>(min_points))<< endl;

  // instantiate icp;
  KD_ICP_3D icp;
  icp.setFixed(fixed_tree);
  icp.setMoving(moving_tree);
  icp.X.setIdentity();
  int iteration_num=0;
    std::vector<size_t> fixed_good_leaves;
  fixed_tree.selectNodeIndices(fixed_good_leaves, IsGoodLeafPredicate<KDNodeType>(icp.min_points_in_leaf));
  if (dump_gnuplot)
    dumpGnuplot(fixed_tree, fixed_good_leaves, moving_tree, icp.moving_leaves_indices, icp.X);
  while (1) {
    char c;
    cin >> c;
    t_start=getTime();
    if (! icp.oneRound()) {
      cerr << "fail" << endl;
      return -1;
    }
    ++iteration_num;
    cerr << "iter: " << iteration_num
         << " time[ms]: " << getTime()-t_start
         << " chi2: " << icp.chi2
         << " inl:  " << icp.num_inliers
         << " out:  " << icp.num_outliers
         << " bad:  " << icp.num_bad
         << " eno:  " << icp.num_err_normal
         << " efn:  " << icp.num_err_fn
         << " del: " << (icp.X.matrix()-X_gt.matrix()).norm() << endl;
    if (dump_gnuplot)
      dumpGnuplot(fixed_tree, fixed_good_leaves, moving_tree, icp.moving_leaves_indices, icp.X);
    cerr << "press a key" << endl;
  }
}
