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

run_all_op_tests() {
    local op_impl_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../faiss/npu/ops/op_impl"

    if [ ! -d "$op_impl_dir" ]; then
        echo "[ERROR] Error: op_impl directory not found at $op_impl_dir"
        return 1
    fi

    local op_count=0
    local success_count=0
    local fail_count=0
    local failed_ops=""

    echo "================================================================="
    echo "          Running all operator tests"
    echo "================================================================="
    echo ""

    for op_dir in "$op_impl_dir"/*; do
        if [ -d "$op_dir" ]; then
            local op_name=$(basename "$op_dir")
            local test_script="$op_dir/test/test.sh"
            if [ -f "$test_script" ]; then
                op_count=$((op_count + 1))

                echo "[INFO] [$op_count] Running test for operator: $op_name"
                echo "-----------------------------------------------------------------"

                pushd "$op_dir/test" > /dev/null 2>&1
                if bash test.sh; then
                    echo "SUCCESS: $op_name"
                    success_count=$((success_count + 1))
                else
                    echo "FAILED: $op_name"
                    fail_count=$((fail_count + 1))
                    failed_ops="$failed_ops $op_name"
                fi
                popd > /dev/null 2>&1

                echo ""
            fi
        fi
    done

    echo "================================================================="
    echo "                        Summary"
    echo "================================================================="
    echo "[INFO] Total operators tested: $op_count"
    echo "[INFO] Success: $success_count"
    echo "[INFO] Failed: $fail_count"

    if [ -n "$failed_ops" ]; then
        echo "[ERROR] Failed operators:$failed_ops"
    fi

    echo ""

    if [ $fail_count -eq 0 ]; then
        echo "[INFO] All tests passed!"
        return 0
    else
        return 1
    fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    run_all_op_tests
fi
