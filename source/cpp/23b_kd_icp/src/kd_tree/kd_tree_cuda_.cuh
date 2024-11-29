#pragma once
#include "cuda_common/cuda_common.h"
#include "kd_tree_.h"
#include "kd_tree_cpu_.h"

template <typename KDTreeType_>
struct KDTreeCUDA_: public KDTreeType_{
  using KDTreeType = KDTreeType_;
  using KDTreeCPUType = KDTreeCPU_<KDTreeType>;
  using KDTreeCUDAType = KDTreeCUDA_<KDTreeType>;
  using PointType  = typename KDTreeType::PointType;
  using KDNode     = typename KDTreeType::KDNode;
  using Scalar     = typename KDTreeType::Scalar;
  static constexpr int Dim=PointType::RowsAtCompileTime;

  KDTreeCUDAType* _device_self=0;
  size_t* _good_leaves_indices_ptr=0;
  size_t  _num_good_leaves=0;

  template<typename PredicateType_>
  KDTreeCUDA_(const KDTreeCPUType& host_src, const PredicateType_& predicate) {
    this->_num_nodes=host_src._num_nodes;
    this->_num_points=0;
    this->_points_ptr=0;

    // allocate the nodes
    CUDA_CHECK(cudaMalloc((void**)&this->_nodes_ptr,
                          sizeof(KDNode)*this->_num_nodes));
    
    CUDA_CHECK(cudaMemcpy(this->_nodes_ptr,
                          host_src._nodes_ptr,
                          sizeof(KDNode)*host_src._num_nodes,
                          cudaMemcpyHostToDevice));

    // select the good leaves, and store the indices
    std::vector<size_t> good_leaves_indices;
    host_src.selectNodeIndices(good_leaves_indices, predicate);

    _num_good_leaves=good_leaves_indices.size();
    CUDA_CHECK(cudaMalloc((void**)&_good_leaves_indices_ptr,
                          sizeof(size_t)*_num_good_leaves));
    CUDA_CHECK(cudaMemcpy(_good_leaves_indices_ptr,
                          &good_leaves_indices[0],
                          sizeof(size_t)*_num_good_leaves,
                          cudaMemcpyHostToDevice));

    
    CUDA_CHECK(cudaMalloc((void**)&_device_self, sizeof(KDTreeCUDAType)));
    CUDA_CHECK(cudaMemcpy(_device_self, this, sizeof(KDTreeCUDAType), cudaMemcpyHostToDevice));
  }
  
  KDTreeCUDA_(const KDTreeCUDAType& device_src){
    this->_num_nodes=device_src._num_nodes;
    this->_num_points=0;
    this->_points_ptr=0;
    CUDA_CHECK(cudaMalloc((void**)&this->_nodes_ptr, sizeof(KDNode)*device_src._num_nodes));
    CUDA_CHECK(cudaMemcpy(this->_nodes_ptr, device_src._nodes_ptr, sizeof(KDNode)*this->_num_nodes, cudaMemcpyDeviceToDevice));
    _num_good_leaves=device_src._num_good_leaves;
    CUDA_CHECK(cudaMalloc((void**)&_good_leaves_indices_ptr,
                          sizeof(size_t)*_num_good_leaves));
    CUDA_CHECK(cudaMemcpy(_good_leaves_indices_ptr,
                          device_src._good_leaves_indices_ptr,
                          sizeof(size_t)*_num_good_leaves,
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMalloc((void**)&_device_self, sizeof(KDTreeCUDAType)));
    CUDA_CHECK(cudaMemcpy(_device_self, this, sizeof(KDTreeCUDAType),cudaMemcpyHostToDevice));
  }

  ~KDTreeCUDA_() {
    if (this->_nodes_ptr) {
      CUDA_CHECK(cudaFree(this->_nodes_ptr));
      CUDA_CHECK(cudaFree(_device_self));
      this->_nodes_ptr=0;
    }
  }
};
