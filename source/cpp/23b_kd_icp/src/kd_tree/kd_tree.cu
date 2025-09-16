#include "cuda_common/cuda_common.h"
#include "kd_tree_.h"
#include "kd_tree_predicates_.h"
#include "kd_tree_impl_.h"

#include "kd_tree_cpu_.h"
#include "kd_tree_cpu_impl_.h"

#include "kd_tree_cuda_.h"
#include "kd_tree_cuda_impl_.h"
#include "flat_leaf_policy_.h"
#include "count_leaf_policy_.h"

template struct KDTree_<Eigen::Vector2f>;
template struct KDTree_<Eigen::Vector3f>;
template struct KDTreeCPU_< Eigen::Vector2f >;
template struct KDTreeCPU_< Eigen::Vector3f >;
template struct KDTreeCUDA_< Eigen::Vector2f >;
template struct KDTreeCUDA_< Eigen::Vector3f >;

template std::ostream& operator << (std::ostream& os, const KDNode_<Eigen::Vector2f>& n);
template std::ostream& operator << (std::ostream& os, const KDNode_<Eigen::Vector3f>& n);

template struct FlatLeafPolicy_<KDNode_<Eigen::Vector2f> >;
template struct FlatLeafPolicy_<KDNode_<Eigen::Vector3f> >;
template struct CountLeafPolicy_<KDNode_<Eigen::Vector2f> >;
template struct CountLeafPolicy_<KDNode_<Eigen::Vector3f> >;

template KDTreeCPU_< Eigen::Vector3f >::KDTreeCPU_<FlatLeafPolicy_<KDNode_<Eigen::Vector3f> > >
(KDTreeCPU_< Eigen::Vector3f >::PointsVectorType&, const  FlatLeafPolicy_<KDNode_<Eigen::Vector3f> >&);

template KDTreeCPU_< Eigen::Vector2f >::KDTreeCPU_<FlatLeafPolicy_<KDNode_<Eigen::Vector2f> > >
(KDTreeCPU_< Eigen::Vector2f >::PointsVectorType&, const  FlatLeafPolicy_<KDNode_<Eigen::Vector2f> >&);

template KDTreeCPU_< Eigen::Vector3f >::KDTreeCPU_<CountLeafPolicy_<KDNode_<Eigen::Vector3f> > >
(KDTreeCPU_< Eigen::Vector3f >::PointsVectorType&, const  CountLeafPolicy_<KDNode_<Eigen::Vector3f> >&);

template KDTreeCPU_< Eigen::Vector2f >::KDTreeCPU_<CountLeafPolicy_<KDNode_<Eigen::Vector2f> > >
(KDTreeCPU_< Eigen::Vector2f >::PointsVectorType&, const  CountLeafPolicy_<KDNode_<Eigen::Vector2f> >&);

