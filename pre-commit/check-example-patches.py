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

"""Run security and conflict checks on excluded Milvus example patches."""

import os
import shutil
import subprocess
from pathlib import Path


PATCH_DIR = "faiss/npu/examples/milvus-ascend/patches"


def main():
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to check example patches")
    tracked = subprocess.check_output([git, "ls-files", "-z", "--", PATCH_DIR])
    patches = [
        os.fsdecode(name)
        for name in tracked.split(b"\0")
        if name.endswith(b".patch") and Path(os.fsdecode(name)).is_file()
    ]
    if not patches:
        return 0

    commands = [
        ["detect-private-key", *patches],
        ["check-merge-conflict", "--assume-in-merge", *patches],
    ]
    commands.extend(
        [
            "./gitleaks",
            "detect",
            "--no-git",
            "--redact",
            "--config=pre-commit/.gitleaks.toml",
            "--source",
            patch,
        ]
        for patch in patches
    )
    failed = False
    for command in commands:
        if subprocess.run(command, check=False).returncode:
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
