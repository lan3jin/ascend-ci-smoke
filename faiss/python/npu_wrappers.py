# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from faiss.loader import *


###########################################
# NPU functions
###########################################


def index_cpu_to_npu_multiple_py(resources, index, co=None, npus=None):
    if npus is None:
        npus = range(len(resources))
    vres = NpuResourcesVector()
    vdev = Int32Vector()
    for i, res in zip(npus, resources):
        vdev.push_back(i)
        vres.push_back(res)
    return index_cpu_to_npu_multiple(vres, vdev, index, co)


def index_cpu_to_all_npus(index, co=None, nnpu=-1):
    index_npu = index_cpu_to_npus_list(index, co=co, npus=None, nnpu=nnpu)
    return index_npu


def index_cpu_to_npus_list(index, co=None, npus=None, nnpu=-1):
    if (npus is None) and (nnpu == -1):
        npus = range(get_num_npus())
    elif (npus is None) and (nnpu != -1):
        npus = range(nnpu)
    res = [StandardNpuResources() for _ in npus]
    index_npu = index_cpu_to_npu_multiple_py(res, index, co, npus)
    return index_npu


###########################################
# NpuIndexBinaryFlat smart search
###########################################
#
# handle_IndexBinary monkey-patches all IndexBinary subclasses with a
# replacement_search assuming uint8 queries and int32 distances.
# NpuIndexBinaryFlat also takes float queries (BinaryFloat path), so override
# search with a dtype-based dispatcher after handle_IndexBinary runs.
# searchFloat stays callable directly when explicit D/I buffers are needed.

def _install_binary_smart_search():
    if 'NpuIndexBinaryFlat' not in globals():
        return  # NPU extension not built

    the_class = globals()['NpuIndexBinaryFlat']
    _original_search = the_class.search  # handle_IndexBinary's replacement_search

    def _smart_search(self, x, k, *, params=None):
        x = np.ascontiguousarray(x)
        n, d = x.shape

        if x.dtype == np.uint8:
            # Hamming path — reuse handle_IndexBinary's replacement_search
            # (it auto-allocates int32 distances + int64 labels)
            return _original_search(self, x, k, params=params)

        if x.dtype.kind == 'f':
            # BinaryFloat path — swig-native searchFloat returns nothing,
            # we must allocate D/I buffers ourselves.
            # The C++ side strides through x by this->d, so validate the
            # shape here to avoid reading past the numpy buffer.
            if d != self.d:
                raise ValueError(
                    f"NpuIndexBinaryFlat.search: query dimension {d} does not "
                    f"match index dimension {self.d}"
                )
            if k <= 0:
                raise ValueError(
                    f"NpuIndexBinaryFlat.search: k must be positive, got {k}"
                )
            x = x.astype(np.float32)
            D = np.empty((n, k), dtype=np.float32)
            I = np.empty((n, k), dtype=np.int64)
            self.searchFloat(n, swig_ptr(x), k,
                             swig_ptr(D), swig_ptr(I))
            return D, I

        raise TypeError(
            f"NpuIndexBinaryFlat.search: unsupported query dtype {x.dtype}. "
            f"Expected uint8 (Hamming) or float32 (BinaryFloat)."
        )

    the_class.search = _smart_search
