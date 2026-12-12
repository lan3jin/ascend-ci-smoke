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

namespace faiss {
namespace npu {

/// Options for cloning indices to/from NPU
struct NpuClonerOptions {
    /// Storage backend for NpuIndexFlat.
    /// 0 = Float16, 1 = Int8 (matches NpuFlatStorageType).
    /// INT8 Flat cannot be cloned from CPU float IndexFlat; build it directly
    /// and call add_ex/search_ex with external int8 data.
    int storageType = 0;

    /// Set verbose options on the index
    bool verbose = false;

    /// For IndexIVF indices: whether to use float16 for lookup tables
    bool useFloat16 = true;

    /// For IndexIVF indices: indices options
    int indicesOptions = 0;

    /// For IndexIVF indices: reserve memory for this number of vectors
    idx_t reserveVecs = 0;
};

struct NpuMultipleClonerOptions : public NpuClonerOptions {
    /// Whether to shard the index across NPUs, versus replication
    /// across NPUs
    bool shard = false;

    /// IndexIVF::copy_subset_to subset type (for future IVF support)
    int shard_type = 1;
};

} // namespace npu
} // namespace faiss
