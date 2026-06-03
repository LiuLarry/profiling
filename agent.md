# Profiling 项目记录

## 项目概述

- 项目名称: profiling
- 项目路径: /root/projects/profiling
- 创建时间: 2026-06-03
- 负责人: 千参
- 目标: 在 910B NPU 上使用 torch-npu 采集 profiling 数据并生成分析报告

---

## 环境信息

- 服务器: 910B (192.168.0.42), 8x Ascend 910B3
- Driver: 24.1.0.3, npu-smi 24.1.0.3
- 宿主机 CANN: 8.0.1 (ascend-toolkit)
- 容器镜像: quay.io/ascend/vllm-ascend:v0.19.1rc1-a3-openeuler
- 容器内 CANN: 8.5.1 (自带，与 driver 不兼容)
- 容器名: profiling-910b
- torch: 2.9.0+cpu, torch_npu: 2.9.0

---

## 过程记录

### 2026-06-03

- [成功] 项目目录 /root/projects/profiling 创建完成
- [成功] agent.md 文件生成完成
- [成功] 编写 profile_op.py：6个算子（matmul_1024/2048, conv2d, linear, softmax, layernorm）+ torch_npu profiler 采集
- [成功] 编写 analyze.py：分析报告生成脚本
- [成功] 镜像下载: quay.io/ascend/vllm-ascend:v0.19.1rc1-a3-openeuler (16.5GB)
- [成功] 容器启动: profiling-910b，挂载宿主机 CANN 8.0.1 toolkit（覆盖容器内不兼容的 8.5.1）
- [成功] 环境验证: torch 2.9.0 + torch_npu 2.9.0, 8x Ascend910B3 可用
- [成功] Baseline 计时: 6个算子全部完成，耗时 0.124~0.311ms
- [成功] Profiling 采集: 使用 torch_npu.profiler 采集 CPU+NPU 活动，生成 operator_details.csv / kernel_details.csv / step_trace_time.csv
- [成功] 分析报告生成: report.md，包含算子耗时统计、Profiler详情、Kernel级分析、优化建议

---

## 关键发现

1. 容器内自带 CANN 8.5.1 与宿主机 Driver 24.1.0.3 不兼容 → 必须挂载宿主机 CANN 8.0.1
2. torch.profiler.ProfilerActivity 无 NPU 属性 → 需使用 torch_npu.profiler.ProfilerActivity.NPU
3. linear 算子最耗时 (0.311ms)，其中 Host 开销占比大 (272~310μs vs Device 107~108μs)
4. layernorm Device 耗时极低 (8.8μs)，但 Host 开销高 (242~325μs)，可能存在调度瓶颈
5. conv2d 的 trans_TransData 等待时间很长 (7524μs)，数据搬运是瓶颈

---

## 失败记录

### 失败1: 容器内 CANN 8.5.1 算子执行失败
- 时间: 2026-06-03 14:17
- 操作: docker exec 运行 torch_npu 算子
- 错误: RuntimeError: call aclnnAdd failed, error code 561103 — ParseDynamicKernels fail, AclOpKernelInit failed
- 原因: 容器自带 CANN 8.5.1 与宿主机 Driver 24.1.0.3 (compatible CANN ≤7.6.99) 版本不匹配
- 解决: 挂载宿主机 /usr/local/Ascend/ascend-toolkit 到容器，覆盖容器内 CANN，使用 8.0.1

### 失败2: torch.profiler.ProfilerActivity.NPU 不存在
- 时间: 2026-06-03 14:21
- 操作: 使用 torch.profiler.profile + ProfilerActivity.NPU 采集 profiling
- 错误: type object 'torch._C._profiler.ProfilerActivity' has no attribute 'NPU'
- 原因: torch_npu 注册后端为 PrivateUse1，标准 torch.profiler 不识别 NPU activity
- 解决: 改用 torch_npu.profiler 模块（from torch_npu import profiler as npu_profiler），其 ProfilerActivity 包含 NPU

### 失败3: 镜像 tag nightly-releases-v0.20.2rc-a3-openeuler.0603 在 910B 拉取失败
- 时间: 2026-06-03 14:15
- 操作: docker pull quay.io/ascend/vllm-ascend:nightly-releases-v0.20.2rc-a3-openeuler.0603
- 错误: manifest not found
- 原因: 该 tag 在 quay.io registry 不存在（560T 上可能是本地 build）
- 解决: 改用 v0.19.1rc1-a3-openeuler tag
