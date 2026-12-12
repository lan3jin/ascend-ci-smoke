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

#include <cstdint>
#include <vector>

namespace faiss {
namespace npu {

using aclnnRotateAndL2AtFp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* vectors,
        const aclTensor* vectorSize,
        const aclTensor* matrix,
        const aclTensor* rotateResultOut,
        const aclTensor* l2ResultOut,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnRotateAndL2AtFp32FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnMatmulAtFp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* a,
        const aclTensor* b,
        const aclTensor* out,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnMatmulAtFp32FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnDistanceIvfRabitqL2Fp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queryl2,
        const aclTensor* querylut,
        const aclTensor* centroidslut,
        const aclTensor* queryid,
        const aclTensor* centroidsid,
        const aclTensor* centroidsl2,
        const aclTensor* base,
        const aclTensor* offset,
        const aclTensor* actualSize,
        const aclTensor* indexl2,
        const aclTensor* indexl1,
        const aclTensor* indexl2offset,
        const aclTensor* indexl1offset,
        const aclTensor* ids,
        const aclTensor* filterAttrs,
        int64_t metricType,
        int64_t topk,
        const aclTensor* resultOut,
        const aclTensor* minResultOut,
        const aclTensor* flagOut,
        const aclTensor* topkIdsOut,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceIvfRabitqL2Fp32FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnTopkIvfRabitqFp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnTopkIvfRabitqFp32FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnIndexCodeAndPrecomputeGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* vectorNum,
        const aclTensor* indexes,
        const aclTensor* indexesl2,
        const aclTensor* centroid,
        const aclTensor* centroidl2,
        int64_t metricType,
        const aclTensor* codesResultOut,
        const aclTensor* l2ResultOut,
        const aclTensor* l1ResultOut,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnIndexCodeAndPrecomputeFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

struct RaBitQNpuOps {
    aclnnRotateAndL2AtFp32GetWorkspaceSizeFuncType rotateGetWorkspaceSize =
            nullptr;
    aclnnRotateAndL2AtFp32FuncType rotate = nullptr;
    aclnnMatmulAtFp32GetWorkspaceSizeFuncType matmulGetWorkspaceSize = nullptr;
    aclnnMatmulAtFp32FuncType matmul = nullptr;
    aclnnDistanceIvfRabitqL2Fp32GetWorkspaceSizeFuncType
            distanceGetWorkspaceSize = nullptr;
    aclnnDistanceIvfRabitqL2Fp32FuncType distance = nullptr;
    aclnnTopkIvfRabitqFp32GetWorkspaceSizeFuncType topkGetWorkspaceSize =
            nullptr;
    aclnnTopkIvfRabitqFp32FuncType topk = nullptr;
    aclnnIndexCodeAndPrecomputeGetWorkspaceSizeFuncType encodeGetWorkspaceSize =
            nullptr;
    aclnnIndexCodeAndPrecomputeFuncType encode = nullptr;

    bool available() const {
        return rotateGetWorkspaceSize && rotate && matmulGetWorkspaceSize &&
                matmul && distanceGetWorkspaceSize && distance &&
                topkGetWorkspaceSize && topk;
    }

    bool encodeAvailable() const {
        return encodeGetWorkspaceSize && encode;
    }

    /// Names of the required operators whose entry points are missing from
    /// the loaded custom opapi library. Empty when available() is true.
    std::vector<const char*> missingOps() const {
        std::vector<const char*> missing;
        if (!rotateGetWorkspaceSize) {
            missing.push_back("aclnnRotateAndL2AtFp32GetWorkspaceSize");
        }
        if (!rotate) {
            missing.push_back("aclnnRotateAndL2AtFp32");
        }
        if (!matmulGetWorkspaceSize) {
            missing.push_back("aclnnMatmulAtFp32GetWorkspaceSize");
        }
        if (!matmul) {
            missing.push_back("aclnnMatmulAtFp32");
        }
        if (!distanceGetWorkspaceSize) {
            missing.push_back("aclnnDistanceIvfRabitqL2Fp32GetWorkspaceSize");
        }
        if (!distance) {
            missing.push_back("aclnnDistanceIvfRabitqL2Fp32");
        }
        if (!topkGetWorkspaceSize) {
            missing.push_back("aclnnTopkIvfRabitqFp32GetWorkspaceSize");
        }
        if (!topk) {
            missing.push_back("aclnnTopkIvfRabitqFp32");
        }
        return missing;
    }
};

const RaBitQNpuOps& getRaBitQNpuOps();

} // namespace npu
} // namespace faiss
