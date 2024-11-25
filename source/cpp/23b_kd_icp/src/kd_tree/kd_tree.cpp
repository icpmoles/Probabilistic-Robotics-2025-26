#include "kd_tree_.h"
#include "kd_tree_cpu_.h"
#include "kd_tree_impl_.h"

template struct KDTree_<Eigen::Vector2f>;
template struct KDTree_<Eigen::Vector3f>;
template struct KDTreeCPU_< KDTree_<Eigen::Vector2f> >;
template struct KDTreeCPU_< KDTree_<Eigen::Vector3f> >;
