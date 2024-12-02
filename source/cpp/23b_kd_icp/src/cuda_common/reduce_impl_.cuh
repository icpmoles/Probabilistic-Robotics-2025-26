#include "reduce_.h"
#include <iostream>

using namespace std;


template <typename T, typename Op, int ChunkSize=16>
__global__ void _reduce1(T* dest, T* src, int size) {
  const Op op;
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int start_idx=tid*ChunkSize;
  int end_idx=(tid+1)*ChunkSize < size ? (tid+1)*ChunkSize:size;
  if (start_idx>=size)
    return;
  T acc=src[start_idx];
  for (int i=start_idx+1; i<end_idx; ++i) {
    op(acc,src[i]);
  }
  dest[tid]=acc;
  // printf("reduce1 dest: %d src_start: %d src_end: %d",
  //        tid, start_idx, end_idx);
}

template <typename T, int ChunkSize>
template <typename Op>
T Reduce_<T,ChunkSize>::reduce(T* input, int num_items) {
  using namespace std;
  init(num_items);
  int size=num_items;
  T* src=input;
  T* dest=ws;
  while (size>1) {
    int n_size=roundUp(size, ChunkSize);
    int n_threads=1024;
    int n_blocks  = (n_size + n_threads - 1) / n_threads;
    _reduce1<T, Op, ChunkSize><<<n_blocks, n_threads>>>(dest, src,size);
    std::swap(src, dest);
    size=n_size;
  }
  T out;
  CUDA_CHECK(cudaMemcpy(&out, src, sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}
  
template <typename T, int ChunkSize>
void Reduce_<T,ChunkSize>::init(int num_items) {
  int new_ws_size=roundUp(num_items, ChunkSize);
  if (ws_capacity<new_ws_size) {
    if (ws) {
      CUDA_CHECK(cudaFree(ws));
    }
    CUDA_CHECK(cudaMalloc((void**)&ws, sizeof(T)*new_ws_size));
    ws_capacity=new_ws_size;
  }
}
  
template <typename T, int ChunkSize>
Reduce_<T,ChunkSize>::~Reduce_() {
  if (ws)
    CUDA_CHECK(cudaFree(ws));
  ws=0;
  ws_capacity=0;
}
