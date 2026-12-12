[中文](./README.md) | English

<h1 align="center">Faiss NPU</h1>

<div align="center">

<h2>Ascend NPU Accelerated Version Based on Meta Faiss</h2>

[![Ascend](https://img.shields.io/badge/Community-MindSDK-blue.svg)](https://www.hiascend.com/cn/developer/software/mindsdk)
[![License](https://badgen.net/badge/License/MIT/blue)](LICENSE)

</div>

## ✨ Latest News

<span style="font-size:14px;">

🔹 **[Oct 19, 2026]**: 🚀 [faiss_ascend 26.2.0 Release is now available](https://gitcode.com/Ascend/faiss/releases/v26.2.0)<br>

</span>

## ℹ️ Introduction

**Faiss NPU** is a deeply adapted Ascend NPU-accelerated version based on the open-source Faiss (Facebook AI Similarity Search) v1.13.2 from Meta, providing high-performance hardware acceleration for large-scale vector retrieval. The project fully retains the functions and APIs of Meta Faiss and uses AscendC custom operators to optimize for the hardware features of Ascend NPUs. For more details, see the [Introduction](./faiss/npu/docs/en/00_introduction.md).

<img src="./faiss/npu/docs/en/figures/full_view.svg" width="1200"/>

## ⚙️ Features

### NPU Acceleration Features

This project accelerates the core computation of vector retrieval by using custom operators. For the operator list and the build, deployment, and test instructions, see the [NPU custom operator module](./faiss/npu/ops/README.md).

NPU index and vector transform API documentation:

| Type | Description | Supported Devices |
| --- | --- | --- |
| [Flat](./faiss/npu/docs/en/api/flat.md) | Brute-force search (IndexFlat), supporting FP16/INT8 and L2/IP, with single-device and multi-device sharding/replication. | A2 / A3 / A5 |
| [BinaryFlat](./faiss/npu/docs/en/api/binaryflat.md) | Brute-force binary search (IndexBinaryFlat), supporting Hamming distance and float queries, with device TopK acceleration and automatic paging. | A2 / A3 |
| [IVFPQ](./faiss/npu/docs/en/api/ivfpq.md) | Inverted file plus product quantization, supporting single-device inference and multi-device sharding/replication; training and inference can both run on the NPU. | A2 / A3 |
| [IVFRaBitQ](./faiss/npu/docs/en/api/ivfrabitq.md) | Inverted file plus 1-bit RaBitQ quantization (d=128 only), supporting L2/IP, ID filtering, removal/update, and multi-device sharding/replication. | A2 / A3 / A5 |
| [CAGRA](./faiss/npu/docs/en/api/cagra.md) | Graph-based approximate index, supporting FP32/L2, with graph construction and RaBitQ search on a single device. | A5 |
| [OPQ](./faiss/npu/docs/en/api/opq.md) | Optimized product quantization preprocessing; trains a rotation matrix to improve IVFPQ retrieval accuracy and can be used as a pre-transform for IndexIVFPQ. | A2 / A3 |

> Device mapping: A2 = Atlas 800I A2 inference server (Ascend 910B), A3 = Atlas 800I A3 supernode server (Ascend 910_93), A5 = Ascend 950.

## 🚀 Quick Start

Faiss NPU provides a simple sample to help you quickly experience the retrieval process of Faiss NPU. For details, see [Quick Start](./faiss/npu/docs/en/01_quick_start.md).

## 📦 Installation Guide

Faiss NPU depends on the NPU driver, firmware, and CANN environment. You can compile Faiss NPU from the source code, and then install and deploy it. For the detailed installation steps, see the [Installation Guide](./faiss/npu/docs/en/02_installation_guide.md).

## 📘 Usage Guide

### Documentation Index

| Document | Description |
| --- | --- |
| [Introduction](./faiss/npu/docs/en/00_introduction.md) | Learn about the project background, features, and architecture of Faiss NPU. |
| [Quick Start](./faiss/npu/docs/en/01_quick_start.md) | Quickly experience the Faiss NPU retrieval process by using the sample. |
| [Installation Guide](./faiss/npu/docs/en/02_installation_guide.md) | View the instructions on environment preparation, compilation and installation, and deployment. |
| [API Documentation](./faiss/npu/docs/en/api/) | View the interface descriptions of NPU indexes and vector transforms. |
| [FAQ](./faiss/npu/docs/en/03_faq.md) | Answers to frequently asked questions and usage inquiries. |

## 🗺️ Roadmap

[Roadmap (2026Q3)](https://gitcode.com/Ascend/IndexSDK/issues/126)

## 🔀 Version Maintenance Policy

| Branch | Description |
| --- | --- |
| main | Main development branch |
| v1.13.2-26.2.0 | MindSDK version branch |

## 🛠️ Contribution Guide

You are welcome to contribute to this project. For the contribution process and standards, see the [Contribution Guide](./faiss/npu/docs/en/CONTRIBUTING.md).

## ⚖️ Related Notices

🔹 [License Statement](./LICENSE)<br>
🔹 [Disclaimer](./faiss/npu/docs/en/disclaimer.md)<br>
🔹 [Third-Party Open-Source Software Notice](./faiss/npu/docs/Third_Party_Open_Source_Software_Notice)<br>

## 🤝 Feedback and Discussion

You are welcome to contribute to the community. Before contributing, sign the Open Project Contributor License Agreement (CLA) first.

You are welcome to raise questions and have discussions through the following channels.

| Resource | Description |
| -- | -- |
| [FAQ](./faiss/npu/docs/en/03_faq.md) | Answers to frequently asked questions and usage inquiries. |
| [Create an Issue](https://gitcode.com/Ascend/faiss/issues/create/choose) | Submit bugs, feature requests, or suggestions. |

## 🙏 Acknowledgments

We appreciate every pull request from the community. You are welcome to contribute to Faiss NPU.
