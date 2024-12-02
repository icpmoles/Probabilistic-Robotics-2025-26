#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "get_time.h"
#include "2d/kd_icp_2d.h"
using TraitsType             = KD_ICP_2D_Traits;
#include "typedefs.h"
#include "kd_tree/flat_leaf_policy_.h"

int main(int argc, char** argv) {
  using namespace std;
  bool dump_gnuplot=argc>1;
  if (! dump_gnuplot) {
    cerr << "usage: " << argv[0] << " -gnu | gnuplot" << endl;
    cerr << "or nothing if you want to see it Scalaring" << endl;
  }
  size_t n_lines=20;
  Scalar resolution=0.05;
  Scalar range=20.f;
  int min_points_in_leaf=4;
  int max_points_in_leaf=8;
  float min_normal_incidence=0.1;

  PointsVectorType fixed_container;

  IsLeafPredicate_<KDNodeType> isLeaf;
  IsGoodLeafPredicate_<KDNodeType> isGoodLeaf(min_points_in_leaf, min_normal_incidence);
  FlatLeafPolicy_<KDNodeType> flat_policy;
  flat_policy.min_points=min_points_in_leaf;
  flat_policy.max_points=max_points_in_leaf;
  flat_policy.min_normal_incidence=min_normal_incidence;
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
  KDTreeCPUType fixed_tree_cpu(fixed_container,flat_policy);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(isGoodLeaf)<< endl;

  
  cerr << "pruning (fixed)" << endl;
  fixed_tree_cpu.prune(isGoodLeaf);
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(isGoodLeaf)<< endl;

  PerturbationType x_gt;
  x_gt << 1, 2, 0.3;
  
  IsometryType X_gt=TraitsType::v2t(x_gt);
  IsometryType inv_X_gt=X_gt.inverse();
  
  PointsVectorType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }
  cerr << "transform[gt]: " << endl << X_gt.matrix() << endl;
  cerr << "build_tree (moving)" << endl;
  t_start=getTime();
  KDTreeCPUType moving_tree_cpu(moving_container, flat_policy);
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(isGoodLeaf)<< endl;

  cerr << "pruning (moving)" << endl;
  moving_tree_cpu.prune(isGoodLeaf);
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(isGoodLeaf)<< endl;

  KDTreeCUDA_<PointType> fixed_tree_cuda(fixed_tree_cpu);
  KDTreeCUDA_<PointType> moving_tree_cuda(moving_tree_cpu);

  icp_cuda.setFixed(fixed_tree_cuda);
  icp_cuda.setMoving(moving_tree_cuda);
  icp_cuda.X.setIdentity();
  
  icp_cpu.setFixed(fixed_tree_cpu);
  icp_cpu.setMoving(moving_tree_cpu);
  icp_cpu.X.setIdentity();
  
  int iteration_num=0;
  
  cerr << "icp instantiated " << endl;
  
  if (dump_gnuplot)
    dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp_cpu.X);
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
    if (dump_gnuplot)
      dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp_cpu.X);
    cerr << "press a key" << endl;
  }
}
