#include <iostream>
#include "2d/kd_icp_2d.h"
using TraitsType             = KD_ICP_2D_Traits;
#include "typedefs.h"

using namespace std;

void addLine(PointsVectorType& dest,
             Scalar resolution,
             Scalar width,
             IsometryType origin) {
  size_t num_points=width/resolution;
  size_t k=dest.size();
  dest.resize(dest.size()+num_points);
  for (;k<dest.size();++k) {
    PointType p=PointType::Random()*width;
    p.y()=0;
    dest[k]=origin*p;
  }
}

void generateScene(PointsVectorType& dest,
                   Scalar range,
                   Scalar resolution,
                   int num_lines) {
  for (int i=0; i<num_lines; ++i){
    Scalar line_span=range*0.3;
    PerturbationType pert=PerturbationType::Random();
    pert.head<2>()*=range;
    pert(2)*=M_PI;
    IsometryType iso=TraitsType::v2t(pert);
    //cerr << "iso: " << endl << iso.matrix() << endl;
    addLine(dest, resolution, line_span, iso);
  }
}

void dumpGnuplot(const std::vector<KDNodeType> fixed_good_leaves,
                 const std::vector<KDNodeType> moving_good_leaves,
                 const IsometryType& X) {
  cout << "set size ratio -1" << endl;
  cout << "plot '-' with vectors title \"fixed\", '-' with vectors title \"moving\"" << endl;
  KD_ICP_CPU_<TraitsType>::dumpNodes(cout, fixed_good_leaves);
  cout << "e" << endl;
  KD_ICP_CPU_<TraitsType>::dumpNodes(cout, moving_good_leaves, X);
  cout << "e" << endl;
  cout << endl;
}
