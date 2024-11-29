#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "get_time.h"

#include "3d/kd_icp_3d.h"
using TraitsType             = KD_ICP_3D_Traits;
#include "typedefs.h"

int main(int argc, char** argv) {
  using namespace std;
  bool dump_gnuplot=argc>1;
  if (! dump_gnuplot) {
    cerr << "usage: " << argv[0] << " -gnu | gnuplot" << endl;
    cerr << "or nothing if you want to see it Scalaring" << endl;
  }
  size_t n_lines=8;
  Scalar resolution=0.1;
  Scalar range=20.f;
  PointsVectorType fixed_container;
  int min_points=10;
  // instantiate icp;
  ICPCUDAType icp_cuda;
  ICPCPUType  icp_cpu;
  
  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  generateScene(fixed_container, range, resolution, n_lines);
  //fixed_container.resize(1000);
    
  cerr << "num_points: " << fixed_container.size() << endl;
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "build_tree (fixed)" << endl;
  t_start=getTime();
  KDTreeCPUType fixed_tree_cpu(fixed_container);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(IsLeafPredicate<KDNodeType>()) << endl;
  cerr << "bad_leaves: " << fixed_tree_cpu.countNodes(IsBadLeafPredicate<KDNodeType>(min_points)) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(IsGoodLeafPredicate<KDNodeType>(min_points))<< endl;

  PerturbationType x_gt;
  x_gt << 1, 2, 1, 0.0, 0.3, 0.1;
  
  IsometryType X_gt=TraitsType::v2t(x_gt);
  IsometryType inv_X_gt=X_gt.inverse();
  
  PointsVectorType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }
  cerr << "transform[gt]: " << endl << X_gt.matrix() << endl;
  cerr << "build_tree (moving)" << endl;
  t_start=getTime();
  KDTreeCPUType moving_tree_cpu(moving_container);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(IsLeafPredicate<KDNodeType>()) << endl;
  cerr << "bad_leaves: " << moving_tree_cpu.countNodes(IsBadLeafPredicate<KDNodeType>(min_points)) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(IsGoodLeafPredicate<KDNodeType>(min_points))<< endl;


  // instantiate icp;
  std::vector<KDNodeType> fixed_good_leaves;
  fixed_tree_cpu.selectNodes(fixed_good_leaves, IsGoodLeafPredicate<KDNodeType>(icp_cpu.min_points_in_leaf));
  std::vector<KDNodeType> moving_good_leaves;
  moving_tree_cpu.selectNodes(moving_good_leaves, IsGoodLeafPredicate<KDNodeType>(icp_cpu.min_points_in_leaf));

  KDTreeCUDA_<PointType> fixed_tree_cuda(fixed_tree_cpu, IsGoodLeafPredicate<KDNodeType>(icp_cuda.min_points_in_leaf));
  KDTreeCUDA_<PointType> moving_tree_cuda(moving_tree_cpu, IsGoodLeafPredicate<KDNodeType>(icp_cuda.min_points_in_leaf));

  icp_cuda.setFixed(fixed_tree_cuda);
  icp_cuda.setMoving(moving_tree_cuda);
  icp_cuda.X.setIdentity();

  icp_cpu.setFixed(fixed_tree_cpu);
  icp_cpu.setMoving(moving_tree_cpu);
  icp_cpu.X.setIdentity();
  
  int iteration_num=0;
  
  cerr << "icp instantiated " << endl;
  
  if (dump_gnuplot)
    dumpGnuplot(fixed_good_leaves, moving_good_leaves, icp_cpu.X);
  while (1) {
    char c;
    cin >> c;
    cerr << "/***** CPU ***********/" << endl;
    t_start=getTime();
    int result_cpu = icp_cpu.oneRound();
    icp_cpu.printStatus(cerr);
    cerr << "CPU-Time: " << getTime()-t_start << endl;

    cerr << "/***** CUDA ***********/" << endl;
    t_start=getTime();
    int result_cuda = icp_cuda.oneRound();
    cerr << "CUDA-Time: " << getTime()-t_start << endl;
    icp_cuda.printStatus(cerr);
    


    ++iteration_num;
    // cerr << "iter: " << iteration_num
    //      << " time[ms]: " << getTime()-t_start
    //      << " chi2: " << icp.chi2
    //      << " inl:  " << icp.num_inliers
    //      << " out:  " << icp.num_outliers
    //      << " bad:  " << icp.num_bad
    //      << " eno:  " << icp.num_err_normal
    //      << " efn:  " << icp.num_err_fn
    //      << " del: " << (icp.X.matrix()-X_gt.matrix()).norm() << endl;
    if (dump_gnuplot)
      dumpGnuplot(fixed_good_leaves, moving_good_leaves, icp_cpu.X);
    cerr << "press a key" << endl;
  }
}
