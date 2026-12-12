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

#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/RaBitQOpApi.h>

namespace faiss {
namespace npu {

const RaBitQNpuOps& getRaBitQNpuOps() {
    static const RaBitQNpuOps ops = []() {
        RaBitQNpuOps loaded;
        loaded.rotateGetWorkspaceSize =
                getOpApiFunc<aclnnRotateAndL2AtFp32GetWorkspaceSizeFuncType>(
                        "aclnnRotateAndL2AtFp32GetWorkspaceSize");
        loaded.rotate = getOpApiFunc<aclnnRotateAndL2AtFp32FuncType>(
                "aclnnRotateAndL2AtFp32");
        loaded.matmulGetWorkspaceSize =
                getOpApiFunc<aclnnMatmulAtFp32GetWorkspaceSizeFuncType>(
                        "aclnnMatmulAtFp32GetWorkspaceSize");
        loaded.matmul =
                getOpApiFunc<aclnnMatmulAtFp32FuncType>("aclnnMatmulAtFp32");
        loaded.distanceGetWorkspaceSize = getOpApiFunc<
                aclnnDistanceIvfRabitqL2Fp32GetWorkspaceSizeFuncType>(
                "aclnnDistanceIvfRabitqL2Fp32GetWorkspaceSize");
        loaded.distance = getOpApiFunc<aclnnDistanceIvfRabitqL2Fp32FuncType>(
                "aclnnDistanceIvfRabitqL2Fp32");
        loaded.topkGetWorkspaceSize =
                getOpApiFunc<aclnnTopkIvfRabitqFp32GetWorkspaceSizeFuncType>(
                        "aclnnTopkIvfRabitqFp32GetWorkspaceSize");
        loaded.topk = getOpApiFunc<aclnnTopkIvfRabitqFp32FuncType>(
                "aclnnTopkIvfRabitqFp32");
        loaded.encodeGetWorkspaceSize = getOpApiFunc<
                aclnnIndexCodeAndPrecomputeGetWorkspaceSizeFuncType>(
                "aclnnIndexCodeAndPrecomputeGetWorkspaceSize");
        loaded.encode = getOpApiFunc<aclnnIndexCodeAndPrecomputeFuncType>(
                "aclnnIndexCodeAndPrecompute");
        return loaded;
    }();
    return ops;
}

} // namespace npu
} // namespace faiss
