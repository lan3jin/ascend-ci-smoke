#!/bin/bash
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
#
# Usage: bash run_presmoke.sh <DEVICE_TYPE>
#   DEVICE_TYPE: A2 | A3 | A5 (默认 A2)
#   示例: bash run_presmoke.sh A2

set -e

readonly CUR_DIR=$(dirname "$(readlink -f "$0")")
readonly WHL_DIR=${CUR_DIR}/../.. # ci 拉取的 whl 包所在目录
readonly NPU_SCRIPTS="${CUR_DIR}/../faiss/npu/test/scripts"
readonly _PRESERVE_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-}"
export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
source "${ASCEND_HOME_PATH}/bin/setenv.bash"
if [ -n "${_PRESERVE_VISIBLE_DEVICES}" ]; then
    export ASCEND_RT_VISIBLE_DEVICES="${_PRESERVE_VISIBLE_DEVICES}"
fi

# 检查/安装依赖
echo "[INFO] checking/installing dependencies..."
apt-get update
apt-get install -y libopenblas-dev libopenblas0 swig python3-dev python3-numpy gawk libgtest-dev
pip3 install --upgrade "numpy==1.26.4" -i https://repo.huaweicloud.com/repository/pypi/simple

# 安装 faiss_npu 包，配置环境变量
echo "[INFO] installing faiss_npu..."
shopt -s nullglob
whl_files=(${WHL_DIR}/faiss_ascend-*.whl)
shopt -u nullglob
if [ ${#whl_files[@]} -eq 0 ]; then
    echo "Error: No matching wheel file found in ${WHL_DIR}"
    ls -1 ${WHL_DIR}/*.whl 2>/dev/null || echo "  (none)"
    exit 1
fi
if [ ${#whl_files[@]} -gt 1 ]; then
    echo "[WARN] multiple wheels found, installing the newest one:"
    ls -1t "${whl_files[@]}"
fi
whl_file=$(ls -1t "${whl_files[@]}" | head -n 1)
pip3 install --force-reinstall --no-deps "${whl_file}"
set +e
echo "[INFO] installing ops..."
python3 -m faiss.npu_setup
set -e
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}

# ============================================================
# 解析设备类型参数
# ============================================================
DEVICE_TYPE="${1:-A2}"
if [ "${DEVICE_TYPE}" != "A2" ] && [ "${DEVICE_TYPE}" != "A3" ] && [ "${DEVICE_TYPE}" != "A5" ]; then
    echo "[ERROR] 无效的设备类型: ${DEVICE_TYPE}，支持: A2, A3, A5"
    exit 1
fi
echo "[INFO] 设备类型: ${DEVICE_TYPE}"

# ============================================================
# 辅助函数
# ============================================================
run_test() {
    local script_name="$1"
    shift
    local extra_args="$@"
    echo "[INFO] running ${script_name} ${extra_args}..."
    if python3 "${NPU_SCRIPTS}/${script_name}" ${extra_args} 2>&1; then
        echo "[INFO] ${script_name} passed!"
    else
        echo "[ERROR] ${script_name} failed."
        return 1
    fi
}

# A2/A3 共享测试逻辑
run_a2_a3_tests() {
    echo ""
    echo "============================================================"
    echo "  ${DEVICE_TYPE} 精度 + 接口测试"
    echo "============================================================"
    echo ""

    run_test test_flat_accuracy.py || exit 1
    run_test test_binary_flat_accuracy.py || exit 1
    run_test test_ivfpq_accuracy.py || exit 1
    run_test test_ivfrabitq_accuracy.py --quick || exit 1
    run_test test_ivfpq_accuracy.py --opq --opq-niter 3 --d 128 --nb 5000 || exit 1
    run_test test_ivfpq_accuracy.py --check-copy-to --nb 5000 || exit 1
    run_test test_ivfpq_accuracy.py --metric L2 --nb 5000 || exit 1
    run_test test_ivfpq_accuracy.py --by-residual --nb 5000 || exit 1
    run_test test_ivfpq_accuracy.py --no-use-float16 --nb 5000 || exit 1

    num_npus=$(python3 -c "import faiss; print(faiss.get_num_npus())" 2>/dev/null | tail -1 || echo "0")
    if [ "${num_npus}" -ge 2 ]; then
        run_test test_ivfpq_accuracy.py --replicate-data --device-list 0 1 --nb 5000 || exit 1
    else
        echo "[INFO] 跳过 IVFPQ 多卡副本模式 (需 >= 2 卡)"
    fi

    echo ""
    echo "============================================================"
    echo "  ${DEVICE_TYPE} 性能测试"
    echo "============================================================"
    echo ""

    run_test test_flat_performance.py --nb 10000 || exit 1
    run_test test_binary_flat_performance.py --nb 10000 || exit 1
    run_test test_ivfpq_performance.py --nb 5000 || exit 1
    run_test test_ivfrabitq_performance.py --scale small || exit 1
}

# A5 测试逻辑
run_a5_tests() {
    echo ""
    echo "============================================================"
    echo "  ${DEVICE_TYPE} 精度 + 接口测试"
    echo "============================================================"
    echo ""

    run_test test_flat_accuracy.py || exit 1
    run_test test_ivfrabitq_accuracy.py --quick || exit 1
    run_test test_cagra_accuracy.py --synthetic --min-recall 0.0 --min-qps 0 || exit 1

    echo ""
    echo "============================================================"
    echo "  ${DEVICE_TYPE} 性能测试"
    echo "============================================================"
    echo ""

    run_test test_flat_performance.py --nb 10000 || exit 1
    run_test test_ivfrabitq_performance.py --scale small || exit 1
}

# ============================================================
# 运行 presmoke 测试
# ============================================================
echo "[INFO] running presmoke test..."

# A2/A3 相关测试
if [ "${DEVICE_TYPE}" = "A2" ] || [ "${DEVICE_TYPE}" = "A3" ]; then
    source "$(dirname "${BASH_SOURCE[0]}")/run_all_op_tests.sh"
    if run_all_op_tests; then
        echo "[INFO] all ops tests passed!"
    else
        echo "[ERROR] some ops tests failed."
        exit 1
    fi
    run_a2_a3_tests
fi

# A5 相关测试
if [ "${DEVICE_TYPE}" = "A5" ]; then
    run_a5_tests
fi

echo "[INFO] presmoke test finished!"
