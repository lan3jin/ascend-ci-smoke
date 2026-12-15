# Ascend Flat IP operators

The AscendC `distance_flat_ip` and AICPU `topk_flat_cpu` sources and their
build support come from [Ascend Faiss 76ea516](https://gitcode.com/Ascend/faiss/tree/76ea516272eca2dcb0167aa6c5af09732af77424/faiss/npu/ops).

On AArch64 with the CANN 9.2.0 development toolkit, run from this directory:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash ops_build.sh --compute-unit=ascend910b --ops=distance_flat_ip,topk_flat_cpu
```

The installer is generated under `build_out/`. The NPU wheel build uses
`pyproject-npu.toml` and passes the installer path to CMake as
`FAISS_NPU_OPS_PACKAGE`.

## Install the CI wheel

Use CPython 3.11 on Linux AArch64 with Ascend 910B3, CANN 9.2.0,
and the system OpenBLAS runtime. The wheel contains the Faiss extension
and the operator installer.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install ./faiss_ascend-*.whl
faiss-install-ops --install-path "$HOME/faiss-ascend-opp"
vendor="$HOME/faiss-ascend-opp/vendors/faiss_npu_math"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```
