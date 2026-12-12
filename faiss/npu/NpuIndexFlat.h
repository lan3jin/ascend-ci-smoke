/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexFlat.h>

namespace faiss::npu {

/** Exhaustive inner-product search using Ascend CANN for matrix multiplication.
 * Vectors reside on the host. Search transfers tiles to one device and uses
 * Faiss heaps on the host to select the results.
 */
struct NpuIndexFlatIP : Index {
    int device;
    IndexFlatIP storage;

    explicit NpuIndexFlatIP(idx_t d, int device = 0);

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
