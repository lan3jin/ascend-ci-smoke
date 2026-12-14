/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This file is licensed under the MIT License. See LICENSE in the root
 * directory of this source tree.
 */

#include <faiss/npu/NpuIndexFlat.h>

#include <algorithm>
#include <limits>
#include <vector>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/impl/FlatIndex.h>
#include <faiss/npu/utils/CopyUtils.h>

namespace faiss::npu {

// Adapt the FP16 NpuIndexFlatIP path from Ascend/faiss
// (76ea516272eca2dcb0167aa6c5af09732af77424) to the upstream Index interface.
NpuIndexFlatIP::NpuIndexFlatIP(idx_t d, int device)
        : Index(d, METRIC_INNER_PRODUCT), device(device) {
    FAISS_THROW_IF_NOT_MSG(
            d > 0 && d <= std::numeric_limits<int>::max() && d % 16 == 0,
            "NPU Flat dimension must be a positive multiple of 16");
    FAISS_THROW_IF_NOT_MSG(device >= 0, "NPU device ordinal must be nonnegative");

    resources = StandardNpuResources().getResources();
    DeviceScope scope(device);
    resources->initializeForDevice(device);
    flat_data = std::make_unique<FlatIndex>(
            resources.get(), this->d, true, MemorySpace::Device, metric_type);
}

NpuIndexFlatIP::~NpuIndexFlatIP() {
    DeviceScope scope(device);
    flat_data.reset();
}

void NpuIndexFlatIP::add(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT_MSG(
            n >= 0 && n <= std::numeric_limits<uint32_t>::max() - ntotal,
            "NPU Flat database size exceeds the 32-bit label limit");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x, "x is null");

    DeviceScope scope(device);
    auto stream = resources->getDefaultStream(device);
    constexpr idx_t page_size = 32768;
    for (idx_t start = 0; start < n; start += page_size) {
        const idx_t size = std::min(page_size, n - start);
        flat_data->add(x + start * d, size, stream);
        ntotal += size;
    }
}

void NpuIndexFlatIP::reset() {
    DeviceScope scope(device);
    flat_data->reset();
    ntotal = 0;
}

void NpuIndexFlatIP::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_MSG(params, "NPU Flat does not support search parameters");
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be nonnegative");
    FAISS_THROW_IF_NOT_MSG(
            k > 0 && k <= getMaxKSelection(), "unsupported NPU Flat k");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(distances && labels, "result buffers are null");
    constexpr auto empty_score = std::numeric_limits<float>::lowest();
    if (ntotal == 0) {
        std::fill_n(distances, n * k, empty_score);
        std::fill_n(labels, n * k, idx_t{-1});
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x, "x is null");

    DeviceScope scope(device);
    auto stream = resources->getDefaultStream(device);
    constexpr idx_t query_batch_size = 32;
    std::vector<Half> staging(std::min(n, query_batch_size) * d);
    for (idx_t start = 0; start < n; start += query_batch_size) {
        const idx_t size = std::min(query_batch_size, n - start);
        floatToHalfArray(staging.data(), x + start * d, size * d);
        auto queries = toDeviceTemporary<Half, 2>(
                resources.get(), device, staging.data(), stream, {size, d});
        const idx_t offset = start * k;
        flat_data->query(
                queries.data(),
                size,
                static_cast<int>(k),
                distances + offset,
                labels + offset,
                stream);
        for (idx_t i = offset; i < offset + size * k; ++i) {
            if (labels[i] == std::numeric_limits<uint32_t>::max()) {
                distances[i] = empty_score;
                labels[i] = -1;
            }
        }
    }
}

} // namespace faiss::npu
