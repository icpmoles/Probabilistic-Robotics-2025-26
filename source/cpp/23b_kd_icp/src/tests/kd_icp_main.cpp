/**
   this is the (same) main used in all instances
   this file is included in the proper main file
   
 */
int main(int argc, char** argv) {
  using namespace std;
  bool dump_gnuplot=argc>1;
  if (! dump_gnuplot) {
    cerr << "usage: " << argv[0] << " -gnu | gnuplot" << endl;
    cerr << "or nothing if you want to see it Scalaring" << endl;
  }

  // specify the world
  size_t n_items=10;        // n lines or planes
  Scalar resolution=0.05;   // density of points
  Scalar range=20.f;        // range of the world

  // kd_tree parameters for the good leaf predicate abd policy
  int min_points_in_leaf=4;
  int max_points_in_leaf=8;
  int min_normal_incidence=0.1;

  // instantiate predicates and policies
  IsLeafPredicate<KDNodeType> isLeaf;
  IsGoodLeafPredicate<KDNodeType> isGoodLeaf(min_points_in_leaf, min_normal_incidence);

  FlatLeafPolicy_<KDNodeType> flat_policy;
  flat_policy.min_points=min_points_in_leaf;
  flat_policy.max_points=max_points_in_leaf;
  flat_policy.normal_incidence_cos=min_normal_incidence;
  
  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  PointsVectorType fixed_container;
  generateScene(fixed_container, range, resolution, n_items);

    PerturbationType x_gt;
  if (PerturbationType::RowsAtCompileTime==3) {
    x_gt << 1, 2, 0.3;
  } 
  if (PerturbationType::RowsAtCompileTime==6) {
    x_gt << 1, 2, 1, 0.0, 0.3, 0.1;
  } 
           
  cerr << "generate measurements (moving)" << endl;
  IsometryType X_gt=TraitsType::v2t(x_gt);
  IsometryType inv_X_gt=X_gt.inverse();
  
  PointsVectorType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }
  cerr << "transform[gt]: " << endl << X_gt.matrix() << endl;
  cerr << "num_points: " << fixed_container.size() << endl;
  cerr << "Time[ms]: " << getTime()-t_start << endl << endl;
  
  cerr << "build_tree[CPU] (fixed)" << endl;
  t_start=getTime();
  KDTreeCPUType fixed_tree_cpu(fixed_container, flat_policy);
  cerr << "Time[ms]: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(isGoodLeaf)<< endl << endl;

  cerr << "pruning (fixed)" << endl;
  t_start=getTime();
  fixed_tree_cpu.prune(isGoodLeaf);
  cerr << "Time[ms]: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << fixed_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << fixed_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << fixed_tree_cpu.countNodes(isGoodLeaf)<< endl << endl;

  cerr << "build_tree[CPU] (moving)" << endl;
  t_start=getTime();
  KDTreeCPUType moving_tree_cpu(moving_container, flat_policy);
  cerr << "Time[ms]: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(isGoodLeaf)<< endl << endl;

  cerr << "pruning (moving)" << endl;
  t_start=getTime();
  moving_tree_cpu.prune(isGoodLeaf);
  cerr << "Time[ms]: " << getTime()-t_start << endl;
  cerr << "num_nodes: " << moving_tree_cpu.numNodes() << endl;
  cerr << "num_leaves: " << moving_tree_cpu.countNodes(isLeaf) << endl;
  cerr << "good_leaves: " << moving_tree_cpu.countNodes(isGoodLeaf)<< endl << endl;


  /* HERE WE ARE DONE WITH THE WORLD AND TREE GENERATION*/
  
#ifdef __USE_CUDA__
  // instantiate icp;
  cerr << "build_trees[CUDA] (fixed, moving)" << endl;
  t_start=getTime();
  KDTreeCUDA_<PointType> fixed_tree_cuda(fixed_tree_cpu, isGoodLeaf);
  KDTreeCUDA_<PointType> moving_tree_cuda(moving_tree_cpu, isGoodLeaf);
  cerr << "Time[ms]: " << getTime()-t_start << endl << endl;

  KDTreeCUDAType& fixed_tree(fixed_tree_cuda);
  KDTreeCUDAType& moving_tree(moving_tree_cuda);
  ICPCUDAType icp;
#endif
  
#ifdef __USE_CPU__
  KDTreeCPUType& fixed_tree(fixed_tree_cpu);
  KDTreeCPUType& moving_tree(moving_tree_cpu);
  ICPCPUType icp;
#endif
  
  cerr << "initializing icp" << endl;
  t_start=getTime();
  icp.setFixed(fixed_tree);
  icp.setMoving(moving_tree);
  icp.X.setIdentity();
  cerr << "Time[ms]: " << getTime()-t_start << endl << endl;

  int iteration_num=0;
  cerr << "Ready: press a key, 'r' for running a batch of iterations" << endl;
  if (dump_gnuplot)
    dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp.X);

  double time;
  while (1) {
    char c;
    cin >> c;
    int num_rounds=1;
    if (c=='r'){
      cerr << "insert number of rounds" << endl;
      cin >> num_rounds;
      num_rounds=abs(num_rounds);
      cerr << "running for " << num_rounds << " rounds" << endl;
      t_start=getTime();
      for (int i=0; i<num_rounds; ++i) {
        bool result_cpu = icp.oneRound();
        ++iteration_num;
        if (! result_cpu)
          break;
      }
      time=getTime()-t_start;
    } else {
      t_start=getTime();
      bool result_cpu = icp.oneRound();
      ++iteration_num;
      time=getTime()-t_start;
    }
    double iteration_time=(getTime()-t_start)/num_rounds;
    icp.printStatus(cerr);
    cerr << "Time[ms]: " << iteration_time << endl;
    if (dump_gnuplot)
      dumpGnuplot(fixed_tree_cpu, moving_tree_cpu, isGoodLeaf, icp.X);
    cerr << "press a key" << endl;
  }
}
