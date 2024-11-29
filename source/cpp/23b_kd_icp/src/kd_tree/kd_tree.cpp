#include "kd_tree_.h"
#include "kd_tree_cpu_.h"
#include "kd_tree_impl_.h"
#include "kd_tree_cuda_.cuh"

template struct KDTree_<Eigen::Vector2f>;
template struct KDTree_<Eigen::Vector3f>;
template struct KDTreeCPU_< KDTree_<Eigen::Vector2f> >;
template struct KDTreeCPU_< KDTree_<Eigen::Vector3f> >;
template struct KDTreeCUDA_< KDTree_<Eigen::Vector2f> >;
template struct KDTreeCUDA_< KDTree_<Eigen::Vector3f> >;
