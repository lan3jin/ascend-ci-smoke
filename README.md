中文 | [English](./README_en.md)

<h1 align="center">Faiss NPU</h1>

<div align="center">

<h2>基于 Meta Faiss 的昇腾 NPU 加速版本</h2>

[![Ascend](https://img.shields.io/badge/Community-MindSDK-blue.svg)](https://www.hiascend.com/cn/developer/software/mindsdk)
[![License](https://badgen.net/badge/License/MIT/blue)](LICENSE)

</div>

## ✨ 最新消息

<span style="font-size:14px;">

🔹 **[2026.10.19]**：🚀 [faiss_ascend 26.2.0 Release 版本发布](https://gitcode.com/Ascend/faiss/releases/v26.2.0)<br>

</span>

## ℹ️ 简介

**Faiss NPU** 是在 Meta 开源 Faiss（Facebook AI Similarity Search）v1.13.2 基础上深度适配的昇腾 NPU 加速版本，为大规模向量检索提供高性能的硬件加速能力。项目完整保留 Meta Faiss 的功能和 API 接口，并通过 AscendC 自定义算子针对昇腾 NPU 的硬件特性进行优化。更多详情可查看[简介](./faiss/npu/docs/zh/00_introduction.md)。

<img src="./faiss/npu/docs/zh/figures/full_view.svg" alt="Faiss NPU整体架构图：保留Meta Faiss的功能与API接口，通过AscendC自定义算子实现昇腾NPU加速" width="1200"/>

## ⚙️ 功能介绍

### NPU 加速功能

本项目通过自定义算子加速向量检索的核心计算。算子清单及构建、部署、测试说明详见 [NPU 自定义算子模块](./faiss/npu/ops/README.md)。

NPU 索引/向量变换 API 文档：

| 类型 | 功能描述 | 支持设备 |
| --- | --- | --- |
| [Flat](./faiss/npu/docs/zh/api/flat.md) | 暴力检索（IndexFlat），支持 FP16/INT8 与 L2/IP，单卡及多卡分片/副本 | A2 / A3 / A5 |
| [BinaryFlat](./faiss/npu/docs/zh/api/binaryflat.md) | 二值暴力检索（IndexBinaryFlat），支持汉明距离与 float 查询，设备 TopK 加速、自动分页 | A2 / A3 |
| [IVFPQ](./faiss/npu/docs/zh/api/ivfpq.md) | 倒排文件 + 乘积量化，支持单卡推理、多卡分片/副本，可在 NPU 上完成训练与推理 | A2 / A3 |
| [IVFRaBitQ](./faiss/npu/docs/zh/api/ivfrabitq.md) | 倒排文件 + 1-bit RaBitQ 量化（仅 d=128），支持 L2/IP、ID 过滤、删除/更新与多卡分片/副本 | A2 / A3 / A5 |
| [CAGRA](./faiss/npu/docs/zh/api/cagra.md) | 图近似检索索引，支持 FP32/L2，在单卡上完成构图与 RaBitQ 检索 | A5 |
| [OPQ](./faiss/npu/docs/zh/api/opq.md) | 优化乘积量化预处理，训练旋转矩阵以提升 IVFPQ 检索精度，可作为 IndexIVFPQ 前置变换 | A2 / A3 |

> 设备对应关系：A2 = Atlas 800I A2 推理服务器（Ascend 910B），A3 = Atlas 800I A3 超节点服务器（Ascend 910_93），A5 = Ascend 950。

## 🚀 快速入门

Faiss NPU 提供了一个简单样例，帮助用户快速体验通过 Faiss NPU 进行检索的流程。详情可参考[快速入门](./faiss/npu/docs/zh/01_quick_start.md)。

## 📦 安装指南

Faiss NPU 依赖 NPU 驱动、固件和 CANN 环境，支持通过源码编译并安装部署。详细安装步骤请参考[安装指南](./faiss/npu/docs/zh/02_installation_guide.md)。

## 📘 使用指南

### 文档入口

| 文档 | 说明 |
| --- | --- |
| [简介](./faiss/npu/docs/zh/00_introduction.md) | 了解 Faiss NPU 的项目背景、特点和架构 |
| [快速入门](./faiss/npu/docs/zh/01_quick_start.md) | 通过样例快速体验 Faiss NPU 检索流程 |
| [安装指南](./faiss/npu/docs/zh/02_installation_guide.md) | 查看环境准备、编译安装和部署说明 |
| [API 文档](./faiss/npu/docs/zh/api/) | 查看 NPU 索引与向量变换接口说明 |
| [FAQ](./faiss/npu/docs/zh/03_faq.md) | 常见问题解答与使用答疑 |

## 🗺️ Roadmap

[Roadmap（2026Q3）](https://gitcode.com/Ascend/IndexSDK/issues/126)

## 🔀 版本维护策略

| 分支 | 说明 |
| --- | --- |
| main | 主干开发分支 |
| v1.13.2-26.2.0 | MindSDK 版本分支 |

## 🛠️ 贡献指南

欢迎参与项目贡献，贡献流程和规范请参见[贡献指南](./faiss/npu/docs/zh/CONTRIBUTING.md)。

## ⚖️ 相关说明

🔹 《[许可证声明](./LICENSE)》<br>
🔹 《[免责声明](./faiss/npu/docs/zh/disclaimer.md)》<br>
🔹 《[第三方开源软件声明](./faiss/npu/docs/Third_Party_Open_Source_Software_Notice)》<br>

## 🤝 建议与交流

欢迎大家为社区做贡献。贡献前，请先签署开放项目贡献者许可协议（CLA）。

欢迎大家通过以下方式提出问题、交流讨论。

| 资源 | 说明 |
| -- | -- |
| [FAQ](./faiss/npu/docs/zh/03_faq.md) | 常见问题解答与使用答疑 |
| [创建Issue](https://gitcode.com/Ascend/faiss/issues/create/choose) | 提交 Bug、需求或建议 |

## 🙏 致谢

感谢来自社区的每一个 PR，欢迎贡献 Faiss NPU。
