#pragma once
#include "cuda_common/cuda_common.h"

// Workspace item to store the result of one cuda kernel
// that evaluates a point
// it stores the state of J'J and J'b, chi2, and the status variables
// the data are packed to eliminate the redundant symmetric
// values in H and speed up the computation

template <typename TraitsType_>
struct KDICPWsItem_ {
  using Scalar              =  typename TraitsType_::Scalar;
  using ThisType            =  KDICPWsItem_<TraitsType_>;
  static constexpr int BDim =  TraitsType_::PerturbationDim;
  static constexpr int HDim = (BDim+1)*(BDim)/2;
  using AccumulatorType     = Eigen::Matrix<Scalar, HDim+BDim+1, 1>;
  using JacobianType        = Eigen::Matrix<Scalar, 1, BDim>;
  using HessianType         = Eigen::Matrix<Scalar, BDim, BDim>;
  using CoefficientType     = Eigen::Matrix<Scalar, BDim, 1>;
  AccumulatorType accumulator;
  int is_inlier;
  int is_outlier;
  int is_bad;
  int is_err_normal;
  int is_err_fn;

  __host__ __device__ __forceinline__
  void clear() {
    accumulator.setZero();
    is_inlier=0;
    is_outlier=0;
    is_bad=0;
    is_err_normal=0;
    is_err_fn=0;
  }

  __host__ __device__ __forceinline__
  void pack(float chi2, float gamma, const float error, const JacobianType& J ) {
    int k=0;
    for (int r=0; r<BDim; ++r)
      for (int c=r; c<BDim; ++c, ++k)
        accumulator(k)=J(0,r)*J(0,c)*gamma;
    for (int r=0; r<BDim; ++r, ++k)
        accumulator(k)=J(0,r)*error*gamma;
    accumulator(k)=chi2;
  }

  __host__ __device__ __forceinline__
  void unpack(Scalar& chi2, HessianType& H, CoefficientType& b,
                              int& num_inliers,
                              int& num_outliers,
                              int& num_bad,
                              int& num_err_normal,
                              int& num_err_fn) const {
    int k=0;
    for (int r=0; r<BDim; ++r)
      for (int c=r; c<BDim; ++c, ++k)
        H(r,c)=H(c,r)=accumulator(k);
    for (int r=0; r<BDim; ++r, ++k)
      b(r)=accumulator(k);
    chi2=accumulator(k);
    num_inliers=is_inlier;
    num_outliers=is_outlier;
    num_bad=is_bad;
    num_err_normal=is_err_normal;
    num_err_fn=is_err_fn;
  }


  // sum to self (used in reduction)
  __host__ __device__ __forceinline__
  ThisType& operator+=(const ThisType& other) {
    accumulator+=other.accumulator;
    is_inlier+=other.is_inlier;
    is_outlier+=other.is_outlier;
    is_bad+=other.is_bad;
    is_err_normal+=other.is_err_normal;
    is_err_fn+=other.is_err_fn;
    return *this;
  }

  // sum (probably not used_
  __host__ __device__ __forceinline__
  ThisType operator+(const ThisType& other) const {
    ThisType returned=*this;
    returned += other;
    return returned;
  }


};
