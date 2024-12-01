#include <queue>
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


template <typename PointType_>
std::vector<int> KDTree_<PointType_>::breadthFirstPermutation() const  {
  std::vector<int> permutation;
  if (! numNodes())
    return permutation;
  permutation.resize(numNodes());
  size_t pos=0;
  std::deque<int> frontier;
  frontier.push_back(0);
  while (! frontier.empty()) {
    int current_idx=frontier.front();
    frontier.pop_front();
    permutation[pos]=current_idx;
    ++pos;
    const auto& n=_nodes_ptr[current_idx];
    if (n._idx_left>=0)
      frontier.push_back(n._idx_left);
    if (n._idx_right>=0)
      frontier.push_back(n._idx_right);
  }
  permutation.resize(pos);
  return permutation;
}
