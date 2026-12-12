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

import os
import platform
import shutil
import subprocess
import sys
import logging

logger = logging.getLogger(__name__)

_NPU_OPS_RUN = f"ops_faiss_npu_{platform.machine()}.run"
_CANN_DIR = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann")
_NPU_OPS_INSTALL_DIR = os.path.join(_CANN_DIR, "opp", "vendors", "faiss_npu_math")


def is_cann_available():
    return os.path.isdir(_CANN_DIR)


def get_npu_ops_run_path():
    faiss_dir = os.path.dirname(os.path.abspath(__file__))
    run_path = os.path.join(faiss_dir, _NPU_OPS_RUN)
    if not os.path.exists(run_path):
        return None
    return run_path


def is_npu_ops_installed():
    return os.path.isdir(_NPU_OPS_INSTALL_DIR)


_FAISS_CPU_DIST = "faiss-cpu"


def is_faiss_cpu_installed():
    """Check whether the conflicting `faiss-cpu` distribution is installed."""
    try:
        from importlib.metadata import PackageNotFoundError, distribution
    except ImportError:  # Python < 3.8
        return False
    try:
        distribution(_FAISS_CPU_DIST)
    except PackageNotFoundError:
        return False
    return True


def check_faiss_cpu_conflict():
    """Warn if `faiss-cpu` is installed: both packages install into the same
    top-level `faiss` module and overwrite each other's files."""
    if not is_faiss_cpu_installed():
        return
    print(
        "\n"
        "[WARNING] Detected 'faiss-cpu' in the current environment, which "
        "conflicts with this faiss NPU package: both install into the same "
        "top-level 'faiss' module and overwrite each other's files.\n"
        "Please uninstall it and reinstall this package:\n"
        "    pip3 uninstall -y faiss-cpu\n"
        "    pip3 install --force-reinstall --no-deps <this-faiss-whl>\n"
        "Running faiss without doing so may fail or return wrong results.\n",
        file=sys.stderr,
    )


def install_npu_ops():
    run_path = get_npu_ops_run_path()
    if run_path is None:
        raise FileNotFoundError(
            f"{_NPU_OPS_RUN} not found in faiss package. This whl package does not include NPU ops."
        )

    bash_path = shutil.which("bash")
    if bash_path is None:
        raise EnvironmentError("bash executable not found in system PATH")

    if is_npu_ops_installed():
        print(f"NPU ops already installed at {_NPU_OPS_INSTALL_DIR}, skipping.")
        _set_npu_env_vars()
        return

    print(f"Installing NPU ops from {run_path}...")
    install_path = os.path.join(_CANN_DIR, "opp")
    subprocess.check_call([bash_path, run_path, f"--install-path={install_path}"])
    print("NPU ops installed successfully.")
    print(f"  Install dir: {_NPU_OPS_INSTALL_DIR}")
    _set_npu_env_vars()


def _set_npu_env_vars():
    ld_path = os.path.join(_NPU_OPS_INSTALL_DIR, "op_api", "lib")
    if ld_path not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = ld_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        print(f"  Add LD_LIBRARY_PATH={ld_path}")
        script = sys.argv[0] if sys.argv else ""
        if script and os.path.isfile(script):
            print("  Restarting process to apply LD_LIBRARY_PATH...", file=sys.stderr)
            os.execv(sys.executable, [sys.executable] + sys.argv)

    if _NPU_OPS_INSTALL_DIR not in os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""):
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = _NPU_OPS_INSTALL_DIR + ":" + os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
        print(f"  Add ASCEND_CUSTOM_OPP_PATH={_NPU_OPS_INSTALL_DIR}")


def main():
    try:
        install_npu_ops()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
