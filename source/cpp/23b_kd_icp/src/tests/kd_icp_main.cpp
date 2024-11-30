int main(int argc, char** argv) {
  using namespace std;
  bool dump_gnuplot=argc>1;
  if (! dump_gnuplot) {
    cerr << "usage: " << argv[0] << " -gnu | gnuplot" << endl;
    cerr << "or nothing if you want to see it Scalaring" << endl;
  }
  size_t n_items=8;
  Scalar resolution=0.1;
  Scalar range=20.f;
  PointsVectorType fixed_container;

  int min_points_in_leaf=10;
  IsLeafPredicate<KDNodeType> isLeaf;
  IsGoodLeafPredicate<KDNodeType> isGoodLeaf(min_points_in_leaf);
  IsBadLeafPredicate<KDNodeType> isBadLeaf(min_points_in_leaf);

  FlatLeafPolicy_<KDNodeType> flat_policy;
  
  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  generateScene(fixed_container, range, resolution, n_items);
    
  cerr << "num_points: " << fixed_container.size() << endl;
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "build_tree (fixed)" << endl;
  t_start=getTime();
  KDTreeCPUType fixed_tree_cpu(fixed_container, flat_policy);
  cerr << "time: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "bad_leaves: " << fixed_tree_cpu.countNodes(isBadLeaf) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(isGoodLeaf)<< endl;

  PerturbationType x_gt;
  if (PerturbationType::RowsAtCompileTime==3) {
    x_gt << 1, 2, 0.3;
  } 
  if (PerturbationType::RowsAtCompileTime==6) {
    x_gt << 1, 2, 1, 0.0, 0.3, 0.1;
  } 
           
  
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
  cerr << "bad_leaves: " << moving_tree_cpu.countNodes(isBadLeaf) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(isGoodLeaf)<< endl;


#ifdef __USE_CUDA__
  // instantiate icp;
  KDTreeCUDA_<PointType> fixed_tree_cuda(fixed_tree_cpu, isGoodLeaf);
  KDTreeCUDA_<PointType> moving_tree_cuda(moving_tree_cpu, isGoodLeaf);

  KDTreeCUDAType& fixed_tree(fixed_tree_cuda);
  KDTreeCUDAType& moving_tree(moving_tree_cuda);
  ICPCUDAType icp;
#endif
  
#ifdef __USE_CPU__
  KDTreeCPUType& fixed_tree(fixed_tree_cpu);
  KDTreeCPUType& moving_tree(moving_tree_cpu);
  ICPCPUType icp;
#endif
  
  icp.setFixed(fixed_tree);
  icp.setMoving(moving_tree);
  icp.X.setIdentity();
  int iteration_num=0;
  cerr << "icp instantiated " << endl;
  if (dump_gnuplot)
    dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp.X);
  while (1) {
    char c;
    cin >> c;
    t_start=getTime();
    int result_cpu = icp.oneRound();
    icp.printStatus(cerr);
    cerr << "Time: " << getTime()-t_start << endl;
    ++iteration_num;
    if (dump_gnuplot)
      dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp.X);
    cerr << "press a key" << endl;
  }
}
