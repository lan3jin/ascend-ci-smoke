# DistanceIVFRabitqL2FP32Simt

## 功能说明

IVFRaBitQ L2 距离 SIMT 路径。

该算子由 IndexSDK tech_v26.2.0 IVFRaBitQ 路径迁移，按 Faiss NPU 算子目录结构改写。芯片配置：ascend910b / ascend910_93 / ascend950。

## 调用说明

上层通过 `faiss::npu::OpsManager` 以 opType `DistanceIVFRabitqL2FP32Simt` 注册并执行。构建：

```bash
cd faiss/npu/ops && bash ops_build.sh
```
