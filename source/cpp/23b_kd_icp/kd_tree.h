#include <Eigen/Core>
#include <Eigen/StdVector>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <memory>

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
  VectorType _direction;
  VectorType _normal;
  size_t _idx_start=0, _idx_end=0;
  KDNodePtr _left, _right;
  bool _has_normal=false;
  
  inline size_t size() const {return _idx_end-_idx_start;}
  
  inline bool whichSide(const VectorType& v) const {
    return _direction.dot(v-_mean)>0;
  }

  inline bool isLeaf() const {
    return !_left && !_right;
  }
  
  inline bool hasNormal() const {
    return _has_normal;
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

  void label(Scalar normal_eigenratio){
    VectorType accumulator=VectorType::Zero();
    using CovarianceType=Eigen::Matrix<Scalar, Dim, Dim>;
    CovarianceType cov=CovarianceType::Zero();
    for (size_t i=_idx_start; i<_idx_end; ++i) {
      auto& v=_container[i];
      accumulator+=v;
      cov+=v*v.transpose();
    }
    _mean=accumulator/size();
    cov *= 1./(size()-1);
    cov-=_mean*_mean.transpose();
    static Eigen::SelfAdjointEigenSolver<CovarianceType> eig;
    eig.computeDirect(cov);
    _direction=eig.eigenvectors().col(Dim-1);
    _normal=eig.eigenvectors().col(0);
    // canonize directions based on viewpoint
    if (_mean.dot(_normal)>0) {
      _direction=-_direction;
      _normal=-_normal;
    }
    if (eig.eigenvalues()(Dim-1)<=1e-9) {
      _has_normal=false;
    } else {
      _has_normal = (eig.eigenvalues()(0)/eig.eigenvalues()(Dim-1)) < normal_eigenratio;
    }
  }

  KDNode_(ContainerType& cont, size_t start_range, size_t end_range, float normal_eigenratio, int min_points=10):
    _container(cont),
    _left(nullptr),
    _right(nullptr)
  {
    using namespace std;
    _idx_start=start_range;
    _idx_end=end_range;
    label(normal_eigenratio);
    if (size()<=min_points) {
      //cerr << this << " is_leaf " << size() <<endl;
      return;
    }
    auto middle=splitRange();
    // cerr << this << " idx_start: " << _idx_start << " _idx_end: " << _idx_end << " _middle: " << middle << endl;
    _left.reset(new KDNode(_container, _idx_start, middle, normal_eigenratio, min_points));
    _right.reset(new KDNode(_container, middle, _idx_end, normal_eigenratio, min_points));
  }
  
  KDNode_(ContainerType& c, float normal_eigenratio=1e-2, int min_points=10):
    KDNode_(c, 0, c.size(), normal_eigenratio, min_points) {}
  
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

  size_t numNodes() const {
    return 1+
      (_left?_left->numNodes():0)+
      (_right?_right->numNodes():0);
  }

  template <typename OutputIterator_>
  OutputIterator_& getLeaves(OutputIterator_ &dest, bool with_normal) const {
    if (isLeaf()){
      if (! with_normal || hasNormal())
      *dest=this;
      ++dest;
      return dest;
    }
    if (_left)
      _left->getLeaves(dest, with_normal);
    if (_right)
      _right->getLeaves(dest, with_normal);
    return dest;
  }
      
};
