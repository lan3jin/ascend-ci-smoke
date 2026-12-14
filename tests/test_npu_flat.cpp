/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <vector>

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/npu/NpuIndexFlat.h>

namespace {

void compare_with_cpu(faiss::idx_t nb, faiss::idx_t nq, faiss::idx_t k) {
    constexpr int d = 32;
    std::vector<float> base(nb * d);
    for (faiss::idx_t i = 0; i < nb; ++i) {
        base[i * d] = float(i) / 16;
        base[i * d + 1] = float(i % 7) / 16;
    }

    std::vector<float> queries(nq * d);
    for (faiss::idx_t i = 0; i < nq; ++i) {
        queries[i * d] = (i % 2 == 0) ? 1.0f : -1.0f;
        // Keep neighboring scores distinct after the device's FP16 rounding.
        queries[i * d + 1] = 1.0f / 32;
    }

    faiss::IndexFlatIP cpu(d);
    faiss::npu::NpuIndexFlatIP npu(d);
    const auto half = nb / 2;
    cpu.add(nb, base.data());
    npu.add(half, base.data());
    npu.add(nb - half, base.data() + half * d);
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<float> expected(nq * k), scores(nq * k);
    std::vector<faiss::idx_t> expected_ids(nq * k), labels(nq * k);
    cpu.search(nq, queries.data(), k, expected.data(), expected_ids.data());
    npu.search(nq, queries.data(), k, scores.data(), labels.data());
    ASSERT_EQ(labels, expected_ids);
    for (size_t i = 0; i < scores.size(); ++i) {
        EXPECT_NEAR(scores[i], expected[i], 4e-2f);
    }
}

TEST(TestNpuFlatIP, AcrossQueryBatches) {
    compare_with_cpu(1031, 35, 4);
}

TEST(TestNpuFlatIP, PadsWhenKExceedsDatabaseSize) {
    compare_with_cpu(3, 1, 5);
}

TEST(TestNpuFlatIP, ResetAndEmptySearch) {
    faiss::npu::NpuIndexFlatIP npu(32);
    const float vector[32] = {1};
    npu.add(1, vector);
    npu.reset();
    EXPECT_EQ(npu.ntotal, 0);

    faiss::idx_t label = 0;
    float score = 0;
    npu.search(1, vector, 1, &score, &label);
    EXPECT_EQ(label, -1);
    npu.add(1, vector);
    npu.search(1, vector, 1, &score, &label);
    EXPECT_EQ(label, 0);
    EXPECT_FLOAT_EQ(score, 1);
}

} // namespace
