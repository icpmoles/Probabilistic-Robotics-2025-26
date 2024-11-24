#include "kd_icp_2d.h"
#include "kd_icp/kd_icp_.cpp"

// explicit instantiation
template struct KD_ICP_<KD_ICP_2D_Traits>; 
template void dumpNodes<KD_ICP_2D::NodesContainerType, KD_ICP_2D::IsometryType>(std::ostream&, const KD_ICP_2D::NodesContainerType&, const KD_ICP_2D::IsometryType&);
