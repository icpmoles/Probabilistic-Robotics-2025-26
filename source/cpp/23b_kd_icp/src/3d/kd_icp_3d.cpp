#include "kd_icp_3d.h"
#include "kd_icp/kd_icp_.cpp"

// explicit instantiation
template struct KD_ICP_<KD_ICP_3D_Traits>; 
template void dumpNodes<KD_ICP_3D::NodesContainerType, KD_ICP_3D::IsometryType>(std::ostream&, const KD_ICP_3D::NodesContainerType&, const KD_ICP_3D::IsometryType&);
