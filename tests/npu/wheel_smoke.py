# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import faiss
import numpy as np


def main():
    assert Path(faiss.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())

    base = np.zeros((8, 32), dtype=np.float32)
    base[:, 0] = np.arange(1, 9, dtype=np.float32) / 8
    queries = np.zeros((2, 32), dtype=np.float32)
    queries[:, 0] = [1, -1]

    cpu = faiss.IndexFlatIP(32)
    npu = faiss.NpuIndexFlatIP(32)
    assert isinstance(faiss.downcast_index(npu), faiss.NpuIndexFlatIP)
    for index in cpu, npu:
        index.add(base)
    expected_distances, expected_ids = cpu.search(queries, 3)
    distances, ids = npu.search(queries, 3)

    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(distances, expected_distances, rtol=0, atol=1e-3)


if __name__ == "__main__":
    main()
