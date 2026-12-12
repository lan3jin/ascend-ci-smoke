/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>

namespace faiss {
namespace npu {

// TopK
using aclnnTopkFlatCpuGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnTopkFlatCpuFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// Flat float distance
using aclnnDistanceFlatIpGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* mask,
        const aclTensor* shaped,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* maxDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceFlatIpFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnDistanceFlatL2GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* mask,
        const aclTensor* shaped,
        const aclTensor* l2PreNorm,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* minDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceFlatL2FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// Flat int8 distance
using aclnnDistanceInt8FlatL2GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* mask,
        const aclTensor* base,
        const aclTensor* norm,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* minDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceInt8FlatL2FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnDistanceInt8FlatCosGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* mask,
        const aclTensor* base,
        const aclTensor* queryNorm,
        const aclTensor* baseNorm,
        const aclTensor* attr,
        const aclTensor* dist,
        const aclTensor* maxDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceInt8FlatCosFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// Flat binary distance
using aclnnFaissDistFlatHammingGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* base,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* maxDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnFaissDistFlatHammingFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// Binary-float distance
using aclnnFaissDistBinaryFloatGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queries,
        const aclTensor* base,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* maxDist,
        const aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnFaissDistBinaryFloatFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

struct FlatTopkCpuOps {
    aclnnTopkFlatCpuGetWorkspaceSizeFuncType topkFlatCpuGetWorkspaceSize;
    aclnnTopkFlatCpuFuncType topkFlatCpu;
};

struct FlatDistanceIPOps {
    aclnnDistanceFlatIpGetWorkspaceSizeFuncType distanceFlatIpGetWorkspaceSize;
    aclnnDistanceFlatIpFuncType distanceFlatIp;
};

struct FlatDistanceL2Ops {
    aclnnDistanceFlatL2GetWorkspaceSizeFuncType distanceFlatL2GetWorkspaceSize;
    aclnnDistanceFlatL2FuncType distanceFlatL2;
};

struct FlatDistanceInt8L2Ops {
    aclnnDistanceInt8FlatL2GetWorkspaceSizeFuncType
            distanceInt8FlatL2GetWorkspaceSize;
    aclnnDistanceInt8FlatL2FuncType distanceInt8FlatL2;
};

struct FlatDistanceInt8CosOps {
    aclnnDistanceInt8FlatCosGetWorkspaceSizeFuncType
            distanceInt8FlatCosGetWorkspaceSize;
    aclnnDistanceInt8FlatCosFuncType distanceInt8FlatCos;
};

struct FlatDistanceHammingOps {
    aclnnFaissDistFlatHammingGetWorkspaceSizeFuncType
            distanceFlatHammingGetWorkspaceSize;
    aclnnFaissDistFlatHammingFuncType distanceFlatHamming;
};

struct FlatDistanceBinaryFloatOps {
    aclnnFaissDistBinaryFloatGetWorkspaceSizeFuncType
            distanceBinaryFloatGetWorkspaceSize;
    aclnnFaissDistBinaryFloatFuncType distanceBinaryFloat;
};

struct FlatFloatOps {
    const FlatTopkCpuOps* topk;
    const FlatDistanceIPOps* distanceIp;
    const FlatDistanceL2Ops* distanceL2;
};

struct FlatInt8Ops {
    const FlatTopkCpuOps* topk;
    const FlatDistanceInt8L2Ops* distanceL2;
    const FlatDistanceInt8CosOps* distanceCos;
};

// 当前 soc 是否为 Ascend950（A5）
bool isAscend950();

// 默认只在 A5(Ascend950) 上开启，A2/A3 保持原有堆实现；
int64_t topkFastFlags();

// 是否跳过每 block 的 mDist 清零：A5(950) 的 with950 内核自身会清零
// 极值 buffer，且 TopK 只读 ntotal/burstLen 以内的 burst，host 侧清零
// 可省；A2/A3 的基算子依赖这次清零，必须保留。
bool skipMDistMemset();

const FlatTopkCpuOps& getFlatTopkCpuOps();
const FlatDistanceIPOps& getFlatDistanceIPOps();
const FlatDistanceL2Ops& getFlatDistanceL2Ops();
const FlatDistanceInt8L2Ops& getFlatDistanceInt8L2Ops();
const FlatDistanceInt8CosOps& getFlatDistanceInt8CosOps();
const FlatDistanceHammingOps& getFlatDistanceHammingOps();
const FlatDistanceBinaryFloatOps& getFlatDistanceBinaryFloatOps();

} // namespace npu
} // namespace faiss
