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

#include "distance_int8_flat_cos.h"

extern "C" __global__ __aicore__ void distance_int8_flat_cos(
        GM_ADDR queryData,
        GM_ADDR mask,
        GM_ADDR baseData,
        GM_ADDR queryNormData,
        GM_ADDR baseNormData,
        GM_ADDR actualSize,
        GM_ADDR result,
        GM_ADDR resultMax,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(DistanceInt8FlatCosTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            DistanceInt8FlatCosTilingData, tilingData, tiling);
    IndexOps::DistanceInt8FlatCos op(tilingData);
    if ASCEND_IS_AIV {
        op.Init(queryData,
                mask,
                baseData,
                queryNormData,
                baseNormData,
                actualSize,
                result,
                resultMax,
                flag);
    }
    op.Process();
}
