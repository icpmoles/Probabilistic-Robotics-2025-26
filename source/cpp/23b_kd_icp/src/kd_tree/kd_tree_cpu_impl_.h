#include "kd_tree_cpu_.h"
template <typename PointType_>
void KDTreeCPU_<PointType_>::applyPermutation(const std::vector<size_t>& permutation) {
  if (! permutation.size()== this->numNodes())
    throw std::runtime_error("Permutation size mismatch");
  NodesVectorType dest_nodes;
  for (size_t i=0; i<dest_nodes.size(); ++i){
    auto& dest=dest_nodes[i];
    const auto& src_idx=permutation[i];
    dest=_nodes_storage[src_idx];
    if (dest._idx_left>=0)
      dest._idx_left=permutation[dest._idx_left];
    if (dest._idx_right>=0)
      dest._idx_right=permutation[dest._idx_right];
  }
  _nodes_storage=dest_nodes;
  this->_nodes_ptr=&_nodes_storage[0];
}
