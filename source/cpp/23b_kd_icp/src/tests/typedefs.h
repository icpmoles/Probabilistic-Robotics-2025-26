#pragma once
using PointType              = typename TraitsType::PointType;
using KDNodeType             = typename TraitsType::KDNodeType;
using Scalar                 = typename TraitsType::Scalar;
using IsometryType           = typename TraitsType::IsometryType;
using PerturbationType       = typename TraitsType::PerturbationType;
using ICPCPUType             = KD_ICP_CPU_<TraitsType>;
using ICPCUDAType            = KD_ICP_CUDA_<TraitsType>;
using KDTreeCPUType          = typename ICPCPUType::KDTreeType;
using KDTreeCUDAType         = typename ICPCUDAType::KDTreeType;
using PointsVectorType       = std::vector<PointType>;
using NodesVectorType        = std::vector<KDNodeType>;

void generateScene(PointsVectorType& dest,
                   Scalar range,
                   Scalar resolution,
                   int num_items);

void dumpGnuplot(const std::vector<KDNodeType> fixed_good_leaves,
                 const std::vector<KDNodeType> moving_good_leaves,
                 const IsometryType& X);
