#pragma once
#include "cuda_common.h"
#include <iostream>

template <typename T>
struct OpSum{
  __CUDA_EXPORT_INLINE__
  void operator()(T& a, const T& b) const {
    a+=b;
  }
};

template <typename T>
struct OpMax{
  __CUDA_EXPORT_INLINE__
  void operator()(T& a, const T& b) const {
    a = (a>b)?a:b;
  }
};

template <typename T>
struct OpMin{
  __CUDA_EXPORT_INLINE__
  void operator()(T& a, const T& b) const {
    a = (a<b)?a:b;
  }
};



template <typename T, int ChunkSize=16>
struct Reduce_{
  void init(int num_items);  

  template <typename Op>
  T reduce(T* input, int num_items);  

  ~Reduce_();

  T* ws=0;
  int ws_capacity=0;

};
