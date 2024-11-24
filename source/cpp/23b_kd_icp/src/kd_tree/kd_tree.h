#pragma once
#include <Eigen/Core>
#include <Eigen/StdVector>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <memory>

/*
  remassaged class: labels the leaves with a flat surface with its normal (stored in the direction vector)
 */
template <typename VectorType_>
struct KDNode_{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  
  using VectorType=VectorType_;
  static constexpr int Dim=VectorType::RowsAtCompileTime;
  using Scalar=typename VectorType::Scalar;
  using ContainerType=std::vector<VectorType_, Eigen::aligned_allocator<VectorType> >;
  using KDNode=KDNode_<VectorType>;
  using KDNodePtr=std::unique_ptr<KDNode_<VectorType>>;
  ContainerType& _container;
  VectorType _mean;
  VectorType _direction; // direction or normal (in case of leaf)
  size_t _idx_start=0, _idx_end=0;
  KDNodePtr _left, _right;
  
  inline size_t size() const {return _idx_end-_idx_start;}
  
  inline bool whichSide(const VectorType& v) const {
    return _direction.dot(v-_mean)>0;
  }

  inline bool isLeaf() const {
    return !_left && !_right;
  }
  
  inline bool hasNormal() const {
    return isLeaf() && _direction.squaredNorm()>0;
  }
  
  inline VectorType normal() const {
    if (! isLeaf())
      throw std::runtime_error("no leaf, no normal");
    return _direction;
  }

  inline VectorType direction() const {
    if (isLeaf())
      throw std::runtime_error("is leaf, no direction");
    return _direction;
  }


  inline size_t splitRange() const{
    int s=_idx_start;
    int e=_idx_end-1;
    while (s<=e) {
      bool left_or_right=whichSide(_container[s]);
      if (left_or_right) {
        ++s;
      } else {
        std::swap(_container[s], _container[e]);
        --e;
      }
    }
    return s;
  }

  // returns false if it is a leaf
  // min_points:     if the range is smaller that this number, a degenerated leaf
  //                 (no normal) is constructed
  // max_points:     if the range is higher than this number, it becomes an interna
  //                 node (no leaf is made)
  // min_eigenvalue: if smaller that this the range is degenerated and a leaf is made
  //                 regardless the number of points
  // normal_eigenratio: if the leaf has less than max_points and the ratio between
  //                 lambda min and lambda max is smaller than this value, cov is flat
  //                 and the direction vector becomes the normal
  //                 the normal is reoriented towards the origin
  
  inline bool label(const int min_points,
                    const int max_points,
                    const Scalar min_eigenvalue,
                    const Scalar normal_eigenratio) {
    VectorType accumulator=VectorType::Zero();
    using CovarianceType=Eigen::Matrix<Scalar, Dim, Dim>;
    CovarianceType cov=CovarianceType::Zero();
    for (size_t i=_idx_start; i<_idx_end; ++i) {
      auto& v=_container[i];
      accumulator+=v;
      cov+=v*v.transpose();
    }
    _mean=accumulator/size();
    cov *= 1./(size());
    cov-=_mean*_mean.transpose();

    // too small to make statistics
    if (size()<min_points) {
      _direction.setZero();
      return false;
    }

    static Eigen::SelfAdjointEigenSolver<CovarianceType> eig;
    eig.computeDirect(cov);
    
    // if too many points we split further
    if (size()>=max_points) {
      _direction=eig.eigenvectors().col(Dim-1);
      return true;
    }

    // could be a leaf, we check for the flatness
    const Scalar lambda_max=eig.eigenvalues()(Dim-1);
    const Scalar lambda_min=eig.eigenvalues()(0);

    // degenerated leaf (tempted to blast)
    if (lambda_max<min_eigenvalue) {
      _direction.setZero();
      return false;
    }
    
    const Scalar eigenratio=lambda_min/lambda_max;
    if (eigenratio<normal_eigenratio) {
      // is flat make it a proper leaf
      _direction=eig.eigenvectors().col(0);
      if (_mean.dot(_direction)>0)
        _direction=-_direction;
      return false;
    } else {
      _direction=eig.eigenvectors().col(Dim-1);
      return true;
    }
  }

  KDNode_(ContainerType& cont,
          size_t start_range, size_t end_range,
          int min_points, int max_points,
          float min_eigenvalue, float normal_eigenratio):
    _container(cont),
    _left(nullptr),
    _right(nullptr)
  {
    using namespace std;
    _idx_start=start_range;
    _idx_end=end_range;
    if (! label(min_points, max_points, min_eigenvalue, normal_eigenratio))
      return;
    auto middle=splitRange();
    _left.reset(new KDNode(_container,
                           _idx_start, middle,
                           min_points, max_points,
                           min_eigenvalue, normal_eigenratio)
                );
    _right.reset(new KDNode(_container,
                            middle, _idx_end,
                            min_points, max_points,
                            min_eigenvalue, normal_eigenratio)
                 );
  }
  
  KDNode_(ContainerType& c, int min_points=5, int max_points=10, float min_eigenvalue=1e-3, float normal_eigenratio=1e-2):
    KDNode_(c, 0, c.size(), min_points, max_points, min_eigenvalue, normal_eigenratio) {}
  
  inline size_t searchFast(const VectorType& v) const {
    const KDNode* aux=this;
    while (! aux->isLeaf()) {
      aux = aux->whichSide(v) ? aux->_left.get() : aux->_right.get();
    }
    Scalar min_distance=std::numeric_limits<Scalar>::max();
    size_t min_idx=0;
    for (auto i=aux->_idx_start; i<aux->_idx_end; ++i){
      Scalar d2=(v-_container[i]).squaredNorm();
      if (d2<min_distance) {
        min_distance=d2;
        min_idx=i;
      }
    }
    return min_idx;
  }

  template <typename PredicateType_>
  size_t countNodes(const PredicateType_& predicate) const {
    int count=0;
    if (predicate(*this)){
      count=1;
    }
    if (_left)
      count += _left->countNodes(predicate);
    if (_right)
      count += _right->countNodes(predicate);
    return count;
  }

  inline size_t numNodes() const {
    return countNodes([&](const KDNode&)->size_t {return 1;});
  }
  

  template <typename OutputIterator_, typename PredicateType_>
  OutputIterator_& getNodes(OutputIterator_ &dest, const PredicateType_& predicate) const {
    if (predicate(*this)){
      *dest=this;
      ++dest;
    }
    if (_left)
      _left->getNodes(dest, predicate);
    if (_right)
      _right->getNodes(dest, predicate);
    return dest;
  }
      
};
