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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/IndexUtils.h>

namespace faiss {
namespace npu {

int getMaxKSelection() {
    // Phase 1: we still use a CPU fallback for selectK, so there is no strict
    // kernel-imposed limit yet. We return a conservative default that can be
    // raised when NPU top-k kernels land.
    return 2048;
}

void validateKSelect(int k) {
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= getMaxKSelection(),
            "NPU index only supports top-k selection up to %d (requested %d)",
            getMaxKSelection(),
            k);
}

void validateNProbe(std::size_t nprobe) {
    FAISS_THROW_IF_NOT_FMT(
            nprobe > 0 && nprobe <= (size_t)getMaxKSelection(),
            "NPU IVF index only supports nprobe up to %d (requested %zu)",
            getMaxKSelection(),
            nprobe);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int CreateAclTensorFromDevice(
        void* deviceData,
        const std::vector<int64_t>& shape,
        aclDataType dataType,
        aclTensor** tensor) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(
            shape.data(),
            shape.size(),
            dataType,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            shape.size(),
            deviceData);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed!\n");
              return ACL_ERROR_INVALID_PARAM);
    return 0;
}

} // namespace npu
} // namespace faiss
