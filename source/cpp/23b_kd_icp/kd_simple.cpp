#include "kd_icp_3d.h"
#include <iostream>
#include <sys/time.h>
#include "v2t.h"
#include <fstream>
using namespace std;
using namespace kd_icp_3d;

double getTime() {
  struct timeval tv;
  gettimeofday(&tv, 0);
  return (double)tv.tv_sec*1000.f+(double)tv.tv_usec*1e-3;
}

void addSquare(ContainerType& dest,
                float resolution,
                float width,
                IsometryType origin) {
  cerr << "w: " << width << " res: " << resolution << endl;
  size_t num_points=(width*width)/(resolution*resolution);
  size_t k=dest.size();
  cerr << "n_points: " << num_points << endl;
  dest.resize(dest.size()+num_points);
  for (;k<dest.size();++k) {
    PointType p=PointType::Random()*width;
    p.z()=0;
    dest[k]=origin*p;
  }
}

void generateScene(ContainerType& dest,
                   float range,
                   float resolution,
                   int num_planes) {
  for (int i=0; i<num_planes; ++i){
    float plane_side=range*0.2*drand48();
    PerturbationType pert=PerturbationType::Random();
    pert.head<3>()*=range;
    IsometryType iso=v2t<Scalar>(pert);
    addSquare(dest, resolution, plane_side, iso);
  }
}

int main(int argc, char** argv) {
  using namespace std;
  
  size_t n_planes=50;
  float resolution=0.1;
  Scalar range=100.f;
  Scalar plane_width=5.f;
  ContainerType fixed_container;

  cerr << "generate samples (fixed)" << endl;
  double t_start=getTime();
  generateScene(fixed_container, range, resolution, n_planes);
  
  cerr << "time: " << getTime()-t_start << endl;
  
  cerr << "build_tree (fixed)" << endl;
  t_start=getTime();
  KDType fixed_tree(fixed_container);
  cerr << "time: " << getTime()-t_start << endl;

  PerturbationType x_gt;
  x_gt << 1, 0.3, 1, 0.0, 0.1, 0.1;
  
  IsometryType X_gt=v2t<Scalar>(x_gt);
  IsometryType inv_X_gt=X_gt.inverse();
  
  ContainerType moving_container=fixed_container;
  for (auto& p: moving_container) {
    p=inv_X_gt*p;
  }
  
  cerr << "build_tree (moving)" << endl;
  t_start=getTime();
  KDType moving_tree(moving_container);
  cerr << "time: " << getTime()-t_start << endl;

  // instantiate icp;
  KD_ICP_3D icp;
  icp.setFixed(fixed_tree);
  icp.setMoving(moving_tree);
  icp.X.setIdentity();
  int iteration_num=0;
  NodesContainerType reference_nodes;
  auto output_iterator=std::back_inserter(reference_nodes);
  fixed_tree.getLeaves(output_iterator, true);
  ofstream os_ref("reference.dat");
  dumpNodes(os_ref, reference_nodes);
  ofstream os_mov("moving.dat");
  dumpNodes(os_mov, icp.moving_leaves, icp.X);
  while (1) {
    char c;
    cin >> c;
    t_start=getTime();
    if (! icp.oneRound()) {
      cerr << "fail" << endl;
      return -1;
    }
    cerr << "time: " << getTime()-t_start << endl;
    ++iteration_num;
    cerr << "iteration: " << iteration_num << " chi2: " << icp.chi2 << endl;
    cerr << "  Estimate_norm_delta: " << (icp.X.matrix()-X_gt.matrix()).norm() << endl;
    ofstream os_mov("moving.dat");
    dumpNodes(os_mov, icp.moving_leaves, icp.X);
  }
}
