#include "kd_tree_.h"
#include "kd_node_impl_.h"

  
  
template <typename PointType>
size_t KDTree_<PointType>::searchFast(const PointType& v) const {
  size_t aux_idx=0;
  while (! _nodes_ptr[aux_idx].isLeaf()) {
    const auto& aux = _nodes_ptr[aux_idx];
    aux_idx = aux.whichSide(v) ? aux._idx_left: aux._idx_right;
  }
  const auto& aux = _nodes_ptr[aux_idx];
  Scalar min_distance=std::numeric_limits<Scalar>::max();
  size_t min_idx=0;
  for (auto i=aux._idx_start; i<aux._idx_end; ++i){
    Scalar d2=(v-_points_ptr[i]).squaredNorm();
    if (d2<min_distance) {
      min_distance=d2;
      min_idx=i;
    }
  }
  return min_idx;
}
