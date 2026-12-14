/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This file is licensed under the MIT License. See LICENSE in the root
 * directory of this source tree.
 */

#pragma once

#include <memory>

#include <faiss/Index.h>

namespace faiss::npu {

class FlatIndex;
class NpuResources;

/// Single-device Ascend Flat IP with FP32 input and FP16 device storage.
/// The dimension must be a multiple of 16. Calls on an index must be serialized.
struct NpuIndexFlatIP : Index {
    const int device;
    std::shared_ptr<NpuResources> resources;
    std::unique_ptr<FlatIndex> flat_data;

    explicit NpuIndexFlatIP(idx_t d, int device = 0);
    ~NpuIndexFlatIP() override;

    void add(idx_t n, const float* x) override;
    void reset() override;
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;
};

} // namespace faiss::npu
