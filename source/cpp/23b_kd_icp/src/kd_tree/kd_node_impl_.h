#include <Eigen/Eigenvalues>
#include "kahan_adder.h"

template <typename PointType_>
size_t KDNode_<PointType_>::splitRange(PointType_* _points) const{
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
  
template <typename PointType_>
template <typename LabelPolicy_>
bool KDNode_<PointType_>::label(const PointType_* points,
                                const LabelPolicy_& policy) {

  KahanAdder_<PointType> point_accumulator;
  KahanAdder_<CovarianceType> covariance_accumulator;
  point_accumulator.reset();
  covariance_accumulator.reset();
  
  for (size_t i=_idx_start; i<_idx_end; ++i) {
    const auto& v=points[i];
    point_accumulator.add(v);
    covariance_accumulator.add(v*v.transpose());
  }
  _mean=point_accumulator.sum()/size();
  CovarianceType cov=covariance_accumulator.sum()*(1./size());
  cov-=_mean*_mean.transpose();
  // too small to make statistics
  if (size()<Dim) {
    _direction.setZero();
    return false;
  }
  static Eigen::SelfAdjointEigenSolver<CovarianceType> eig;
  eig.computeDirect(cov);
  KDNodeLabel type=policy(*this, eig.eigenvalues(), eig.eigenvectors());
  switch(type) {
  case IsNode:
    _direction=eig.eigenvectors().col(Dim-1);
    return true;
  case IsBadLeaf:
    _direction.setZero();
    return false;
  case IsGoodLeaf:
    _direction=eig.eigenvectors().col(0);
    if (_mean.dot(_direction)>0)
      _direction=-_direction;
    return false;
  default:
    throw std::runtime_error ("AAARGH");
  }
}

template <typename PointType_>
template <typename LabelPolicy_>
KDNode_<PointType_>::KDNode_(PointType_* points,
                             KDNode* nodes,
                             int& idx,
                             size_t start_range, size_t end_range,
                             const LabelPolicy_& policy):
  _idx_left(-1),
  _idx_right(-1)
{
  using namespace std;
  _idx_start=start_range;
  _idx_end=end_range;
  if (! label(points, policy))
    return;
  auto middle=splitRange(points);
  //cerr << "(n: " << idx;
  ++idx;
  _idx_left=idx;
  nodes[_idx_left]=KDNode(points, nodes, idx,
                                        _idx_start, middle,
                                        policy);
  //cerr << "|";
  ++idx;
  _idx_right=idx;
  nodes[_idx_right]=KDNode(points, nodes, idx,
                                         middle, _idx_end,
                                         policy);
  //cerr <<") ";
}

template <typename PointType_>
std::ostream& operator << (std::ostream& os, const KDNode_<PointType_>& n) {
  os << n._mean.transpose()
     << " " << n._direction.transpose()
     << " " << n._idx_left
     << " " << n._idx_right
     << " " << n._idx_start
     << " " << n._idx_end;
  return os;
}
