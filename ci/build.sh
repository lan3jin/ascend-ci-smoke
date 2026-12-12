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

# 使用 build.sh 构建 faiss_npu whl 包（包含算子 .run），输出到 ci/output 目录
# 使用 build.sh ut 执行 ut 测试（含覆盖率统计，仅统计 faiss/npu 目录）

set -e

readonly CUR_DIR=$(dirname "$(readlink -f "$0")")
readonly TOP_DIR="${CUR_DIR}/.."
readonly OUTPUT_DIR="${CUR_DIR}/output"
export ASCEND_HOME_PATH="/usr/local/Ascend/cann"
source "${ASCEND_HOME_PATH}/bin/setenv.bash"
BUILDTYPE=$1

if [ ! -d "${OUTPUT_DIR}" ] && [ "${BUILDTYPE}" != "ut" ]; then
    mkdir -p "${OUTPUT_DIR}"
fi

# 检查/安装依赖
function check_deps()
{
    echo "[INFO] checking/installing dependencies..."
    apt-get update
    apt-get install -y libopenblas-dev libopenblas0 swig python3-dev python3-numpy gawk libgtest-dev
    pip3 install --upgrade "numpy==1.26.4" -i https://repo.huaweicloud.com/repository/pypi/simple

    CMAKE_MIN_VERSION="3.24.0"
    CMAKE_CUR_VERSION=$(cmake --version | head -n1 | grep -oP '\d+\.\d+\.\d+')
    if ! dpkg --compare-versions "${CMAKE_CUR_VERSION}" ge "${CMAKE_MIN_VERSION}"; then
        echo "[INFO] cmake version ${CMAKE_CUR_VERSION} is lower than ${CMAKE_MIN_VERSION}, installing cmake 3.26.4..."
        cd "${CUR_DIR}"
        if [ -f "cmake-3.26.4-linux-aarch64.tar.gz" ]; then
            echo "[INFO] using cached cmake 3.26.4 installer"
        else
            echo "[INFO] downloading cmake 3.26.4 installer"
            wget https://github.com/Kitware/CMake/releases/download/v3.26.4/cmake-3.26.4-linux-aarch64.tar.gz
        fi
        tar -xzf cmake-3.26.4-linux-aarch64.tar.gz -C /usr/local/
        ln -sf /usr/local/cmake-3.26.4-linux-aarch64/bin/cmake /usr/local/bin/cmake
        ln -sf /usr/local/cmake-3.26.4-linux-aarch64/bin/ctest /usr/local/bin/ctest
        hash -r
    fi

    if [ "$1" = "ut" ]; then
        if ! lcov --version 2>/dev/null | grep -qP '2\.\d+'; then
            echo "[INFO] lcov 2.x not found. Installing lcov 2.2..."
            apt update && apt install -y libcapture-tiny-perl libdatetime-perl libtimedate-perl
            cd "${CUR_DIR}"
            if [ -f "lcov-2.2.tar.gz" ]; then
                echo "[INFO] using cached lcov 2.2 installer"
            else
                echo "[INFO] downloading lcov 2.2 installer"
                wget https://github.com/linux-test-project/lcov/releases/download/v2.2/lcov-2.2.tar.gz
            fi
            tar -xzf lcov-2.2.tar.gz && cd lcov-2.2
            make install
            cd .. && rm -rf lcov-2.2
            hash -r
        else
            echo "[INFO] lcov 2.x is already installed."
        fi
    fi
}

# 构建算子接口 so
function build_ops()
{
    echo "[INFO] building ops_faiss_npu_aarch64.run..."
    cd "${TOP_DIR}/faiss/npu/ops"
    if [ "$1" = "ut" ]; then
        bash ops_deploy.sh
    else
        bash ops_build.sh
    fi
}

# 编译 faiss_npu
function build_faiss_npu()
{
    local build_testing=OFF
    local coverage_args=()
    if [ "$1" = "ut" ]; then
        build_testing=ON
        # 注释掉 CPU 相关测试
        sed -i 's/^  add_subdirectory(tests)$/#  add_subdirectory(tests)/' "${TOP_DIR}/CMakeLists.txt"
        sed -i 's/^  add_subdirectory(perf_tests)$/#  add_subdirectory(perf_tests)/' "${TOP_DIR}/CMakeLists.txt"

        # 覆盖率编译参数
        coverage_args=(
            "-DCMAKE_CXX_FLAGS=--coverage -g -O0 -fno-inline -fno-elide-constructors -fprofile-update=atomic"
            "-DCMAKE_C_FLAGS=--coverage -g -O0 -fprofile-update=atomic"
            "-DCMAKE_EXE_LINKER_FLAGS=--coverage"
            "-DCMAKE_SHARED_LINKER_FLAGS=--coverage"
        )
    fi
    if [ ! -f "${TOP_DIR}/thirdparty/CRoaring/CMakeLists.txt" ]; then
        echo "[INFO] initializing CRoaring submodule..."
        git -C "${TOP_DIR}" submodule update --init --recursive thirdparty/CRoaring
    fi
    echo "[INFO] building faiss_npu (BUILD_TESTING=${build_testing})..."
    # 安全编译加固（不改动开源 faiss 的 CMakeLists.txt，仅通过命令行注入）：
    # 1) 禁用 rpath：禁止向构建产物（含 wheel 内的 Python 扩展 .so）写入运行时路径，
    #    依赖解析统一由 LD_LIBRARY_PATH / 系统库搜索路径完成；
    # 2) 立即绑定：链接时启用 Full RELRO（-z,relro -z,now），消除 GOT 覆盖风险；
    # 3) 符号表剥离：链接参数加 -s，交付 .so 不携带符号表与调试信息；
    # 4) 栈保护与函数加固：-fstack-protector-strong、-D_FORTIFY_SOURCE=2。
    local hardening_args=(
        "-DCMAKE_SKIP_BUILD_RPATH=TRUE"
        "-DCMAKE_SKIP_INSTALL_RPATH=TRUE"
        "-DCMAKE_BUILD_RPATH="
        "-DCMAKE_INSTALL_RPATH="
        "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,relro,-z,now -s"
        "-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-z,relro,-z,now -s"
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-z,relro,-z,now -s"
        "-DCMAKE_CXX_FLAGS=-fstack-protector-strong -D_FORTIFY_SOURCE=2"
    )
    cd ${TOP_DIR} && mkdir -p build && cd build
    if [ "${build_testing}" = "ON" ]; then
        mkdir -p .cmake/api/v1/query
        touch .cmake/api/v1/query/codemodel-v2
    fi
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DFAISS_ENABLE_GPU=OFF \
        -DFAISS_ENABLE_NPU=ON \
        -DBUILD_TESTING=${build_testing} \
        -DFAISS_NPU_TEST_USE_SYSTEM_GTEST=ON \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        "${hardening_args[@]}" \
        "${coverage_args[@]}"
    make -j$(nproc)
}

# 打包 whl
function package_whl()
{
    echo "[INFO] packaging faiss_npu whl..."
    cd "${TOP_DIR}/build/faiss/python" && python3 setup.py bdist_wheel

    local WHL_FILE=$(ls "${TOP_DIR}/build/faiss/python/dist/faiss_ascend-"*.whl)
    cp "${WHL_FILE}" "${OUTPUT_DIR}"

    local ARCH=$(uname -m)
    if [[ "${ARCH}" == "x86_64" || "${ARCH}" == "amd64" ]]; then
        local PLAT="x86_64"
    else
        local PLAT="any"
    fi

    local WHL_BASENAME=$(basename "${WHL_FILE}")
    local NEW_WHL_BASENAME=$(echo "${WHL_BASENAME}" | sed "s/-none-any\.whl/-none-${PLAT}.whl/")

    if [[ "${WHL_BASENAME}" != "${NEW_WHL_BASENAME}" ]]; then
        mv "${OUTPUT_DIR}/${WHL_BASENAME}" "${OUTPUT_DIR}/${NEW_WHL_BASENAME}"
        echo "[INFO] renamed whl to ${NEW_WHL_BASENAME}"
    fi
}

# The analysis program discovers test targets and dependencies from the build.
# No per-source or per-test mapping is maintained here.
readonly UT_PLAN="${TOP_DIR}/build/ut-plan.json"
UT_DIFF_FILE="${UT_DIFF_FILE:-}"

function prepare_ut_diff()
{
    if [ -z "${UT_DIFF_FILE}" ]; then
        if [ -z "${UT_DIFF_BASE:-}" ]; then
            # The PR merge ref's first parent is the target branch.
            if ! git -C "${TOP_DIR}" rev-parse --verify 'HEAD^2' >/dev/null 2>&1; then
                echo "[WARN] no PR merge commit or UT_DIFF_BASE; continuing with the full suite"
                return 0
            fi
            UT_DIFF_BASE=$(git -C "${TOP_DIR}" rev-parse 'HEAD^1')
        fi
        local diff_directory="${TOP_DIR}/build"
        if [ -n "${ATOMGIT_WORKSPACE:-}" ]; then
            diff_directory="${ATOMGIT_WORKSPACE}/artifacts"
        fi
        mkdir -p "${diff_directory}"
        UT_DIFF_FILE="${diff_directory}/code.diff"
        git -C "${TOP_DIR}" diff --binary --full-index --no-color --no-ext-diff --no-textconv \
            "${UT_DIFF_BASE}" HEAD -- > "${UT_DIFF_FILE}"
        echo "[UT] PR diff generated successfully: ${UT_DIFF_FILE}"
    fi
    if [ ! -f "${UT_DIFF_FILE}" ] || [ ! -r "${UT_DIFF_FILE}" ]; then
        echo "[ERROR] PR diff is missing or not readable: ${UT_DIFF_FILE}"
        return 1
    fi
    echo "[UT] UT_DIFF_FILE=${UT_DIFF_FILE}; bytes=$(wc -c < "${UT_DIFF_FILE}")"
    echo "[UT] UT_DIFF_BASE=${UT_DIFF_BASE:-unset}"
}

function plan_ut()
{
    local phase=$1
    local -a args=(
        --root "${TOP_DIR}" --build "${TOP_DIR}/build"
        --diff "${UT_DIFF_FILE}" --base "${UT_DIFF_BASE:-}"
        --phase "${phase}" --plan "${UT_PLAN}"
    )
    if [ "${UT_RUN_ALL:-0}" = "1" ]; then
        args+=(--force-all)
    fi
    if [ -n "${UT_BASE_GRAPH:-}" ]; then
        args+=(--base-graph "${UT_BASE_GRAPH}")
    fi
    python3 "${CUR_DIR}/ut_impact.py" "${args[@]}"
}

# ut
function run_ut()
{
    echo "[INFO] running ut..."
    # 覆盖率路径：跳过分支与全量分支共用
    local coverage_dir="${TOP_DIR}/build/coverage"
    local coverage_info="${coverage_dir}/coverage.info"
    local coverage_report="${coverage_dir}/report"
    local npu_src_dir="$(readlink -f "${TOP_DIR}/faiss/npu")"

    local mode="full"
    if ! mode=$(plan_ut select); then
        echo "[WARN] UT analysis failed; running the full suite"
        mode="full"
    fi
    local test_regex='.*'
    if [ "${mode}" = "selected" ]; then
        test_regex=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ctest_regex"])' "${UT_PLAN}")
    elif [ "${mode}" = "skip" ]; then
        echo "[INFO] UT skipped; report: ${coverage_report}/index.html"
        return 0
    fi

    export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}"
 	export ASCEND_CUSTOM_OPP_PATH="${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}"

    mkdir -p "${coverage_dir}"
    find "${TOP_DIR}/build" -name '*.gcda' -delete 2>/dev/null || true
    lcov --directory "${TOP_DIR}/build" --zerocounters 2>&1 || true

    cd "${TOP_DIR}/build/faiss/npu/test"
    echo "[INFO] checking npu..."
    npu-smi info

    local default_ctest_jobs
    default_ctest_jobs=$(nproc)
    if [ "${default_ctest_jobs}" -gt 4 ]; then
        default_ctest_jobs=4
    fi
    echo "[INFO] UT mode=${mode}; ctest -R '${test_regex}'"
    local ctest_rc=0
    ctest --output-on-failure --no-tests=error -V -R "${test_regex}" \
        -j "${CTEST_JOBS:-${default_ctest_jobs}}" || ctest_rc=$?
    if [ "${ctest_rc}" -ne 0 ]; then
        echo "[ERROR] ut failed (ctest exit ${ctest_rc})"
        return "${ctest_rc}"
    fi

    echo "[INFO] capturing coverage..."
    lcov --directory "${TOP_DIR}/build" \
         --capture \
         --parallel "${LCOV_PARALLEL:-$(nproc)}" \
         --output-file "${coverage_info}" \
         --rc branch_coverage=1 \
         --ignore-errors mismatch,inconsistent,deprecated \
         2>&1

    echo "[INFO] filtering for npu source code..."
    lcov --remove "${coverage_info}" \
         --output-file "${coverage_info}.filtered" \
         --rc branch_coverage=1 \
         --ignore-errors mismatch,inconsistent,unused \
         '/usr/*' \
         '*/test/*' \
         '*/third_party/*' \
         '*/build/*' \
         2>&1

    lcov --extract "${coverage_info}.filtered" \
         --output-file "${coverage_info}.npu" \
         --rc branch_coverage=1 \
         --ignore-errors mismatch,inconsistent \
         "${npu_src_dir}/**" \
         2>&1

    echo "[INFO] generating HTML report..."
    genhtml "${coverage_info}.npu" \
            --output-directory "${coverage_report}" \
            --rc branch_coverage=1 \
            --title "faiss-npu UT Coverage (${mode})" \
            --legend \
            --ignore-errors inconsistent,corrupt \
            2>&1

    echo ""
    echo "============================================"
    echo "  Coverage Report Summary"
    echo "============================================"
    lcov --summary "${coverage_info}.npu" --rc branch_coverage=1 --ignore-errors inconsistent,corrupt 2>&1 || true
    echo ""
    echo "[INFO] HTML report: ${coverage_report}/index.html"
    echo "============================================"
}

# A skipped run overwrites the report with an explicit not-executed page.
if [ "${BUILDTYPE}" = "ut" ]; then
    prepare_ut_diff
    preflight_mode="full"
    if command -v python3 >/dev/null 2>&1; then
        if ! preflight_mode=$(plan_ut preflight); then
            echo "[WARN] UT preflight failed; continuing with the full build"
            preflight_mode="full"
        fi
    fi
    if [ "${preflight_mode}" = "skip" ]; then
        echo "[INFO] no functional changes; skipped NPU build and UT"
        exit 0
    fi
fi

check_deps "${BUILDTYPE}"
build_ops "${BUILDTYPE}"
build_faiss_npu "${BUILDTYPE}"
if [ "${BUILDTYPE}" = "ut" ]; then
    run_ut
    echo "[INFO] finished ut (with coverage report in build/coverage/report/)"
else
    package_whl
    echo "[INFO] finished building, faiss_npu whl is ready in ${OUTPUT_DIR}"
fi
