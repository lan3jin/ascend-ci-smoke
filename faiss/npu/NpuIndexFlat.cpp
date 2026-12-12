/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/npu/NpuIndexFlat.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include <acl/acl.h>
#include <aclnnop/aclnn_mm.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/Heap.h>

namespace faiss::npu {
namespace {

void check_acl(int status, const char* operation) {
    FAISS_THROW_IF_NOT_FMT(
            status == ACL_SUCCESS,
            "%s failed with CANN status %d",
            operation,
            status);
}

// Ascend Faiss also distinguishes an ACL initialization it owns from one
// managed by the application. Keep ACL alive across searches.
struct AclRuntime {
    bool owned;

    AclRuntime() {
        const auto status = aclInit(nullptr);
        if (status != ACL_ERROR_REPEAT_INITIALIZE) {
            check_acl(status, "aclInit");
        }
        owned = status == ACL_SUCCESS;
    }

    ~AclRuntime() {
        if (owned) {
            aclFinalize();
        }
    }
};

struct SearchContext {
    aclrtContext previous = nullptr;
    aclrtContext context = nullptr;

    explicit SearchContext(int device) {
        static const AclRuntime runtime;
        if (aclrtGetCurrentContext(&previous) != ACL_SUCCESS) {
            previous = nullptr;
        }
        check_acl(aclrtCreateContext(&context, device), "aclrtCreateContext");
    }

    ~SearchContext() {
        aclrtDestroyContext(context);
        if (previous) {
            aclrtSetCurrentContext(previous);
        }
    }
};

using DeviceBuffer = std::unique_ptr<void, decltype(&aclrtFree)>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

DeviceBuffer allocate_device(size_t bytes) {
    void* ptr = nullptr;
    if (bytes > 0) {
        check_acl(
                aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
                "aclrtMalloc");
    }
    return {ptr, aclrtFree};
}

Tensor make_tensor(idx_t rows, idx_t cols, void* data, bool transpose = false) {
    const int64_t storage_shape[] = {rows, cols};
    const int64_t shape[] = {transpose ? cols : rows, transpose ? rows : cols};
    const int64_t strides[] = {transpose ? 1 : cols, transpose ? cols : 1};
    Tensor tensor(
            aclCreateTensor(
                    shape,
                    2,
                    ACL_FLOAT,
                    strides,
                    0,
                    ACL_FORMAT_ND,
                    storage_shape,
                    2,
                    data),
            aclDestroyTensor);
    FAISS_THROW_IF_NOT_MSG(tensor, "aclCreateTensor failed");
    return tensor;
}

void multiply(
        const Tensor& queries,
        const Tensor& base,
        const Tensor& scores,
        aclrtStream stream) {
    constexpr int8_t keep_dtype = 0;
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    check_acl(
            aclnnMmGetWorkspaceSize(
                    queries.get(),
                    base.get(),
                    scores.get(),
                    keep_dtype,
                    &workspace_size,
                    &executor),
            "aclnnMmGetWorkspaceSize");
    auto workspace = allocate_device(workspace_size);
    const auto status = aclnnMm(workspace.get(), workspace_size, executor, stream);
    const auto sync_status = aclrtSynchronizeStream(stream);
    check_acl(status, "aclnnMm");
    check_acl(sync_status, "aclrtSynchronizeStream");
}

} // namespace

NpuIndexFlatIP::NpuIndexFlatIP(idx_t d, int device)
        : Index(d, METRIC_INNER_PRODUCT), device(device), storage(d) {
    FAISS_THROW_IF_NOT_MSG(d > 0, "NPU Flat requires a positive dimension");
    FAISS_THROW_IF_NOT_MSG(device >= 0, "NPU device ordinal must be nonnegative");
}

void NpuIndexFlatIP::add(idx_t n, const float* x) {
    storage.add(n, x);
    ntotal = storage.ntotal;
}

void NpuIndexFlatIP::reset() {
    storage.reset();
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
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be positive");
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be nonnegative");
    if (n == 0) {
        return;
    }

    using Heap = CMin<float, idx_t>;
    for (idx_t i = 0; i < n; ++i) {
        heap_heapify<Heap>(k, distances + i * k, labels + i * k);
    }
    if (ntotal == 0) {
        return;
    }

    const idx_t query_tile = std::min<idx_t>(n, 32);
    const idx_t base_tile = std::min<idx_t>(ntotal, 1024);
    const SearchContext context(device);
    aclrtStream stream_handle = nullptr;
    check_acl(aclrtCreateStream(&stream_handle), "aclrtCreateStream");
    const std::unique_ptr<
            std::remove_pointer_t<aclrtStream>,
            decltype(&aclrtDestroyStream)>
            stream(stream_handle, aclrtDestroyStream);

    auto device_queries = allocate_device(query_tile * d * sizeof(float));
    auto device_base = allocate_device(base_tile * d * sizeof(float));
    auto device_scores = allocate_device(query_tile * base_tile * sizeof(float));
    std::vector<float> scores(query_tile * base_tile);
    std::vector<idx_t> ids(base_tile);

    for (idx_t q = 0; q < n; q += query_tile) {
        const idx_t nq = std::min(query_tile, n - q);
        const size_t query_bytes = nq * d * sizeof(float);
        check_acl(
                aclrtMemcpy(
                        device_queries.get(),
                        query_bytes,
                        x + q * d,
                        query_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy queries");
        auto query_tensor = make_tensor(nq, d, device_queries.get());

        for (idx_t b = 0; b < ntotal; b += base_tile) {
            const idx_t nb = std::min(base_tile, ntotal - b);
            const size_t base_bytes = nb * d * sizeof(float);
            check_acl(
                    aclrtMemcpy(
                            device_base.get(),
                            base_bytes,
                            storage.get_xb() + b * d,
                            base_bytes,
                            ACL_MEMCPY_HOST_TO_DEVICE),
                    "aclrtMemcpy base");
            auto base_tensor = make_tensor(nb, d, device_base.get(), true);
            auto score_tensor = make_tensor(nq, nb, device_scores.get());
            multiply(query_tensor, base_tensor, score_tensor, stream.get());

            const size_t score_bytes = nq * nb * sizeof(float);
            check_acl(
                    aclrtMemcpy(
                            scores.data(),
                            score_bytes,
                            device_scores.get(),
                            score_bytes,
                            ACL_MEMCPY_DEVICE_TO_HOST),
                    "aclrtMemcpy scores");
            std::iota(ids.begin(), ids.begin() + nb, b);
            for (idx_t i = 0; i < nq; ++i) {
                const auto offset = (q + i) * k;
                heap_addn<Heap>(
                        k,
                        distances + offset,
                        labels + offset,
                        scores.data() + i * nb,
                        ids.data(),
                        nb);
            }
        }
        for (idx_t i = q; i < q + nq; ++i) {
            heap_reorder<Heap>(k, distances + i * k, labels + i * k);
        }
    }
}

} // namespace faiss::npu
