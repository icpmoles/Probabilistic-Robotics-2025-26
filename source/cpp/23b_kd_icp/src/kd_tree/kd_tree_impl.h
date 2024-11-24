#include <Eigen/Eigenvalues>
#include "kd_tree.h"

template <typename PointType>
size_t KDTree_<PointType>::KDNode::splitRange(PointType* _points) const{
  int s=_idx_start;
  int e=_idx_end-1;
  while (s<=e) {
    bool left_or_right=whichSide(_points[s]);
    if (left_or_right) {
      ++s;
    } else {
      std::swap(_points[s], _points[e]);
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
  
template <typename PointType>
bool KDTree_<PointType>::KDNode::label(const PointType* points,
                                        const int min_points,
                                        const int max_points,
                                        const Scalar min_eigenvalue,
                                        const Scalar normal_eigenratio) {
  PointType accumulator=PointType::Zero();
  using CovarianceType=Eigen::Matrix<Scalar, Dim, Dim>;
  CovarianceType cov=CovarianceType::Zero();
  for (size_t i=_idx_start; i<_idx_end; ++i) {
    const auto& v=points[i];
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

template <typename PointType>
KDTree_<PointType>::KDNode::KDNode(PointType* points,
                                   KDNode* nodes,
                                   int& idx,
                                   size_t start_range, size_t end_range,
                                   int min_points, int max_points,
                                   float min_eigenvalue, float normal_eigenratio):
  _idx_left(-1),
  _idx_right(-1)
{
  using namespace std;
  _idx_start=start_range;
  _idx_end=end_range;
  if (! label(points, min_points, max_points, min_eigenvalue, normal_eigenratio))
    return;
  auto middle=splitRange(points);
  //cerr << "(n: " << idx;
  ++idx;
  _idx_left=idx;
  nodes[_idx_left]=KDNode(points, nodes, idx,
                          _idx_start, middle,
                          min_points, max_points,
                          min_eigenvalue, normal_eigenratio);
  //cerr << "|";
  ++idx;
  _idx_right=idx;
  nodes[_idx_right]=KDNode(points, nodes, idx,
                           middle, _idx_end,
                           min_points, max_points,
                           min_eigenvalue, normal_eigenratio);
  //cerr <<") ";
}
  
  
template <typename PointType>
size_t KDTree_<PointType>::searchFast(const PointType& v) const {
  size_t aux_idx=0;
  while (! _nodes[aux_idx].isLeaf()) {
    const auto& aux = _nodes[aux_idx];
    aux_idx = aux.whichSide(v) ? aux._idx_left: aux._idx_right;
  }
  const auto& aux = _nodes[aux_idx];
  Scalar min_distance=std::numeric_limits<Scalar>::max();
  size_t min_idx=0;
  for (auto i=aux._idx_start; i<aux._idx_end; ++i){
    Scalar d2=(v-_points[i]).squaredNorm();
    if (d2<min_distance) {
      min_distance=d2;
      min_idx=i;
    }
  }
  return min_idx;
}
