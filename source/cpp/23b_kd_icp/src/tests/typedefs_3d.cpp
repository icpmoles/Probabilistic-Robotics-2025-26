#include <iostream>
#include "3d/kd_icp_3d.h"
using TraitsType             = KD_ICP_3D_Traits;
#include "typedefs.h"

using namespace std;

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

const char* DUMP_STRING = "set view equal xyz\n splot '-' with vectors title \"fixed\", '-' with vectors title \"moving\"";
