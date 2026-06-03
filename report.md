# NPU Profiling 分析报告

- 设备: Ascend 910B3 (NPU:0)
- torch: 2.9.0+cpu / torch_npu: 2.9.0
- CANN: 8.0.1 / Driver: 24.1.0.3
- 容器镜像: quay.io/ascend/vllm-ascend:v0.19.1rc1-a3-openeuler
- 采集时间: 2026-06-03

## 1. 算子耗时统计 (Baseline 计时)

| 算子 | 平均(ms) | 最小(ms) | 最大(ms) | 波动(ms) |
|------|---------|---------|---------|---------|
| matmul_1024 | 0.136 | 0.133 | 0.142 | 0.009 |
| matmul_2048 | 0.304 | 0.300 | 0.312 | 0.011 |
| conv2d | 0.188 | 0.180 | 0.206 | 0.026 |
| linear | 0.311 | 0.294 | 0.332 | 0.038 |
| softmax | 0.180 | 0.174 | 0.196 | 0.022 |
| layernorm | 0.136 | 0.131 | 0.152 | 0.022 |

### 耗时排名（慢→快）

1. **linear**: 0.311ms
2. **matmul_2048**: 0.304ms
3. **conv2d**: 0.188ms
4. **softmax**: 0.180ms
5. **layernorm**: 0.136ms
6. **matmul_1024**: 0.136ms

## 2. Profiler 算子详情 (Device 耗时)

### matmul_1024

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::matmul | 43.6 | 0.0 | 104.0 |
| aclnnMatmul | 43.6 | 43.6 | 27.6 |
| aten::matmul | 44.1 | 0.0 | 85.6 |
| aclnnMatmul | 44.1 | 44.1 | 25.3 |
| aten::matmul | 44.0 | 0.0 | 80.1 |
| aclnnMatmul | 44.0 | 44.0 | 20.2 |

### matmul_2048

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::matmul | 253.3 | 0.0 | 94.5 |
| aclnnMatmul | 253.3 | 253.3 | 21.1 |
| aten::matmul | 254.1 | 0.0 | 79.5 |
| aclnnMatmul | 254.1 | 254.1 | 20.2 |
| aten::matmul | 252.7 | 0.0 | 83.7 |
| aclnnMatmul | 252.7 | 252.7 | 20.4 |

### conv2d

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::conv2d | 57.3 | 0.0 | 286.9 |
| aten::conv2d | 57.9 | 0.0 | 205.7 |
| aten::conv2d | 58.2 | 0.0 | 200.0 |

### linear

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::linear | 107.1 | 0.0 | 310.9 |
| aten::linear | 107.8 | 0.0 | 289.3 |
| aten::linear | 108.5 | 0.0 | 272.9 |

### softmax

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::softmax | 121.4 | 0.0 | 126.2 |
| aten::_softmax | 121.4 | 0.0 | 91.5 |
| aclnnSoftmax | 121.4 | 121.4 | 24.4 |
| aten::softmax | 122.2 | 0.0 | 114.8 |
| aten::_softmax | 122.2 | 0.0 | 85.0 |
| aclnnSoftmax | 122.2 | 122.2 | 24.0 |
| aten::softmax | 122.4 | 0.0 | 108.6 |
| aten::_softmax | 122.4 | 0.0 | 80.8 |
| aclnnSoftmax | 122.4 | 122.4 | 23.0 |

### layernorm

| 算子名 | Device Total(μs) | Device Self(μs) | Host Total(μs) |
|--------|-----------------|----------------|---------------|
| aten::layer_norm | 8.8 | 0.0 | 325.7 |
| aten::native_layer_norm | 8.8 | 0.0 | 259.3 |
| aclnnLayerNorm | 8.8 | 8.8 | 29.4 |
| aten::layer_norm | 8.8 | 0.0 | 249.7 |
| aten::native_layer_norm | 8.8 | 0.0 | 214.7 |
| aclnnLayerNorm | 8.8 | 8.8 | 29.1 |
| aten::layer_norm | 8.9 | 0.0 | 241.9 |
| aten::native_layer_norm | 8.9 | 0.0 | 209.5 |
| aclnnLayerNorm | 8.9 | 8.9 | 28.9 |

## 3. Kernel 级别分析

### matmul_1024

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 6 | 598.3 | 1209.1 |
| aclnnMatmul_MatMulCommon_MatMulV2 | 3 | 112.7 | 7.4 |
| aclnnMatmul_MatMulCommon_MemSet | 3 | 19.0 | 585.2 |

### matmul_2048

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 6 | 2376.8 | 974.3 |
| aclnnMatmul_MatMulCommon_MatMulV2 | 3 | 730.4 | 59.0 |
| aclnnMatmul_MatMulCommon_MemSet | 3 | 29.6 | 444.0 |

### conv2d

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| Conv2D1 | 3 | 67.6 | 8.0 |
| trans_TransData_2 | 3 | 51.3 | 0.1 |
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 3 | 46.0 | 1010.3 |
| trans_TransData_1 | 3 | 38.4 | 42.8 |
| trans_TransData_0 | 3 | 16.1 | 7524.4 |

### linear

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| aclnnAddmm_MatMulCommon_MatMulV2 | 3 | 323.4 | 626565.6 |
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 3 | 40.3 | 1300.3 |

### softmax

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 3 | 4745.4 | 934.6 |
| aclnnSoftmax_SoftmaxAiCore_SoftmaxV2 | 3 | 366.0 | 546.1 |

### layernorm

| Kernel | 调用次数 | 总耗时(μs) | 总等待(μs) |
|--------|---------|-----------|-----------|
| aclnnInplaceNormal_DSARandomNormal_DSARandomNormal | 3 | 40.4 | 1135.4 |
| aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3 | 3 | 26.6 | 5363.5 |

## 4. 优化建议

- 最耗时算子: **linear** (0.311ms)
- matmul_2048 比 matmul_1024 慢约 2.2x，符合 O(n³) 复杂度预期
- 所有算子耗时均在亚毫秒级，910B3 单卡计算性能良好
- 建议后续:
  - 使用 msprof 工具采集 AICore 指标（L2Cache、Cube/Vector 利用率）
  - 测试更大规模算子（如 4096x4096 matmul）观察是否达到算力瓶颈
  - 对比 FlashAttention vs Softmax+Matmul 融合效果
  - 开启 L2Cache 采集分析数据搬运效率
