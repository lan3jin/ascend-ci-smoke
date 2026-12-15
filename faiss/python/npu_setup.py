# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import subprocess
from importlib.resources import as_file, files
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Install the bundled Ascend Faiss operators")
    parser.add_argument("--install-path", required=True, type=Path)
    args = parser.parse_args()

    prefix = args.install_path.expanduser().resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    package = files("faiss").joinpath("ops_faiss_npu_aarch64.run")
    with as_file(package) as path:
        subprocess.run(
            ["bash", str(path), f"--install-path={prefix}"],
            check=True,
        )


if __name__ == "__main__":
    main()
