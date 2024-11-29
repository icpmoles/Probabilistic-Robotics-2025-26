#include "kd_icp_cuda_.h"
#include "cuda_common/reduce.h"
#include "cuda_common/reduce_impl.cu"
#include "kd_icp_ws_item.cuh"
#include <iostream>

using namespace std;

template<typename TraitsType_>
struct KD_ICP_CUDAWorkspace_ {
  using WSItem=KDICPWsItem_<TraitsType_>;
  WSItem* _items=0;
  size_t  _items_capacity=0;
  Reduce_<WSItem, 2> _ws_adder;
  
  void resize(int num_items){
    if (num_items>_items_capacity) {
      if (_items) {
        CUDA_CHECK(cudaFree(_items));
      }
      _items_capacity=2*num_items;
      CUDA_CHECK(cudaMalloc((void**)&_items, sizeof(WSItem)*_items_capacity));
      cerr << "item_ptr: " << _items << endl;
      _ws_adder.init(_items_capacity);
    }
  }

  ~KD_ICP_CUDAWorkspace_(){
    if (_items) {
      CUDA_CHECK(cudaFree(_items));
    }
  }
};

template <typename TraitsType_>
KD_ICP_CUDA_<TraitsType_>::KD_ICP_CUDA_() {
  _workspace=new WorkspaceType;
}

template <typename TraitsType_>
KD_ICP_CUDA_<TraitsType_>::~KD_ICP_CUDA_() {
  if (_workspace)
    delete _workspace;
}

template <typename TraitsType_>
void KD_ICP_CUDA_<TraitsType_>::setMoving(const KDTreeType& moving){
  _moving=&moving;
  _workspace->resize(moving._num_good_leaves);
}

template <typename TraitsType_>
void KD_ICP_CUDA_<TraitsType_>::setFixed(const KDTreeType& fixed){
  _fixed=&fixed;
}


template <bool RotateOnly, typename TransformType, typename PointType>
__CUDA_EXPORT_INLINE__
PointType applyIsometry_(const TransformType& X, const PointType& p) {
  PointType returned;
  if constexpr (RotateOnly){
    returned.setZero();
  } else {
    returned=X.translation();
  }
  static constexpr int Dim=PointType::RowsAtCompileTime;
  for (int r=0; r<Dim; ++r)
    for (int c=0; c<Dim; ++c)
      returned(r)+=X.matrix()(r,c)*p(c);
  return returned;
}

template <typename TraitsType_>
__global__ void KD_ICP_kernel(KDICPWsItem_<TraitsType_>* ws,
                              const typename KD_ICP_CUDA_<TraitsType_>::KDTreeType * fixed ,
                              const typename KD_ICP_CUDA_<TraitsType_>::KDTreeType * moving,
                              const typename KD_ICP_CUDA_<TraitsType_>::IsometryType X,
                              int min_points_in_leaf,
                              typename TraitsType_::Scalar min_normal_cos,
                              typename TraitsType_::Scalar max_error,
                              typename TraitsType_::Scalar kernel_threshold){
  
  using KDNodeType = typename KD_ICP_CUDA_<TraitsType_>::KDNodeType;
  using Scalar     = typename TraitsType_::Scalar;
  const IsGoodLeafPredicate<KDNodeType> isGoodLeaf(min_points_in_leaf);

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (fixed->_num_nodes<=0)
    return;
  if (tid>=moving->_num_good_leaves)
    return;
  KDICPWsItem_<TraitsType_>* dest=ws+tid;
  dest->clear();
  int leaf_idx=moving->_good_leaves_indices_ptr[tid];
  const auto& moving_leaf=moving->_nodes_ptr[leaf_idx];
  
  // compute mean and normal of moving in frame of fixed by applyin X
  const auto p_moving=applyIsometry_<false>(X, moving_leaf._mean);
  const auto n_moving=applyIsometry_<true>(X, moving_leaf._direction);

  //const auto p_moving=X*moving_leaf._mean;
  //const auto n_moving=X.linear()*moving_leaf._direction;
  int aux_idx=0;
  while(! fixed->_nodes_ptr[aux_idx].isLeaf()) {
    const auto& aux=fixed->_nodes_ptr[aux_idx];
    aux_idx = aux.whichSide(p_moving) ? aux._idx_left : aux._idx_right;
    //printf(".");
  }
  //printf("tid: %d, m: %d, f: %d\n", tid, leaf_idx, aux_idx);
  const auto& aux=fixed->_nodes_ptr[aux_idx];
  if (! isGoodLeaf(aux)) {
    dest->is_bad=1; // bad leaf;
    return;
  }
  // extract mean and normal (cosmesis)
  const auto& p_fixed=aux._mean;
  const auto& n_fixed=aux._direction;
  typename TraitsType_::Scalar e;
  typename TraitsType_::JacobianType J;
  int result=TraitsType_::errorAndJacobian(e, J, p_fixed, n_fixed, p_moving, n_moving, min_normal_cos, max_error);

  switch(result) {
  case -1:
    dest->is_err_normal=1;
    return;
  case -2:
    //printf("tid: %d, m: %d, f: %d, r: %d, e: %f, me:%f\n", tid, leaf_idx, aux_idx, result, e, max_error);
    dest->is_err_fn=1;
    return;
  default:;
  }
  
  Scalar chi2=e*e;
  Scalar gamma=1;

  if (chi2>kernel_threshold) {
    dest->is_outlier=1;
    gamma=sqrt(kernel_threshold/chi2);
  }  else {
    dest->is_inlier=1;
  }
  dest->pack(chi2, gamma, e, J);
  // printf("tid: %d, m: %d, f: %d, r: %d, e: %f, l:%f\n", tid, leaf_idx, aux_idx, result, e, gamma);

}
                                   
template <typename TraitsType_>
bool KD_ICP_CUDA_<TraitsType_>::oneRound(){
  int n_threads=1024;
  int n_blocks  = (_moving->_num_good_leaves + n_threads - 1) / n_threads;
  // cerr << "call kernel (linearize)| " << " n_size: " << _moving->_num_good_leaves << " n_threads: " << n_threads << " n_blocks: " << n_blocks << " item_ptr: " << _workspace->_items << endl;  
  KD_ICP_kernel<<<n_blocks, n_threads>>>(_workspace->_items,
                                         _fixed->_device_self,
                                         _moving->_device_self,
                                         this->X,
                                         this->min_points_in_leaf,
                                         this->min_normal_cos,
                                         this->max_error,
                                         this->kernel_threshold);
  // cerr << "reduce" << _moving->_num_good_leaves << endl;
  using MySum=OpSum<KDICPWsItem_<TraitsType_> >;
  KDICPWsItem_<TraitsType_> result=_workspace->_ws_adder.template reduce<MySum>(_workspace->_items, (int)_moving->_num_good_leaves);
  result.unpack(this->chi2,
                this->H,
                this->b,
                this->num_inliers,
                this->num_outliers,
                this->num_bad,
                this->num_err_normal,
                this->num_err_fn);
  
  int good_measurements=this->num_outliers+this->num_inliers;
  if (good_measurements<this->min_good_measurements) {
    cerr << "good: " << good_measurements << endl;
    return false;
  }
  // apply perturbation
  this->dx=(this->H+HessianType::Identity()*this->damping).ldlt().solve(- this->b);
  this->X=TraitsType::v2t(this->dx)*this->X;
  return true;
}
