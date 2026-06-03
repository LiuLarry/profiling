"""
简单算子 profiling 脚本
在 910B NPU 上运行，使用 torch_npu 采集 profiling 数据
"""
import torch
import torch_npu
from torch_npu import profiler as npu_profiler
import time
import json
import os
from datetime import datetime

# 初始化 NPU
device = "npu:0"
print(f"torch: {torch.__version__}")
print(f"torch_npu: {torch_npu.__version__}")
print(f"NPU available: {torch.npu.is_available()}")
print(f"NPU count: {torch.npu.device_count()}")
print(f"Device name: {torch.npu.get_device_name(0)}")

# ============ 定义简单算子 ============

def matmul_op(n: int, device: str):
    """矩阵乘法算子"""
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    torch.npu.synchronize()
    start = time.time()
    c = torch.matmul(a, b)
    torch.npu.synchronize()
    elapsed = time.time() - start
    return elapsed, c

def conv2d_op(device: str):
    """2D卷积算子"""
    x = torch.randn(1, 3, 224, 224, device=device)
    conv = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1).to(device)
    torch.npu.synchronize()
    start = time.time()
    y = conv(x)
    torch.npu.synchronize()
    elapsed = time.time() - start
    return elapsed, y

def linear_op(device: str):
    """线性层算子 (类似MLP)"""
    x = torch.randn(32, 4096, device=device)
    linear = torch.nn.Linear(4096, 4096).to(device)
    torch.npu.synchronize()
    start = time.time()
    y = linear(x)
    torch.npu.synchronize()
    elapsed = time.time() - start
    return elapsed, y

def softmax_op(device: str):
    """Softmax算子 (注意力机制核心)"""
    x = torch.randn(32, 32, 128, 128, device=device)
    torch.npu.synchronize()
    start = time.time()
    y = torch.nn.functional.softmax(x, dim=-1)
    torch.npu.synchronize()
    elapsed = time.time() - start
    return elapsed, y

def layernorm_op(device: str):
    """LayerNorm算子"""
    x = torch.randn(32, 4096, device=device)
    ln = torch.nn.LayerNorm(4096).to(device)
    torch.npu.synchronize()
    start = time.time()
    y = ln(x)
    torch.npu.synchronize()
    elapsed = time.time() - start
    return elapsed, y

# ============ Profiling 采集 ============

def run_with_profiling(op_func, op_name, output_dir, **kwargs):
    """使用 torch_npu profiler 采集单个算子的 profiling 数据"""
    op_dir = os.path.join(output_dir, op_name)
    os.makedirs(op_dir, exist_ok=True)

    # 预热
    for _ in range(3):
        op_func(**kwargs)
    
    # 使用 torch_npu profiler 采集
    with npu_profiler.profile(
        activities=[
            npu_profiler.ProfilerActivity.CPU,
            npu_profiler.ProfilerActivity.NPU,
        ],
        schedule=npu_profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=npu_profiler.tensorboard_trace_handler(op_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for i in range(5):
            elapsed, result = op_func(**kwargs)
            prof.step()

    # 记录耗时
    return elapsed

def run_simple_timing(op_func, op_name, repeats=10, **kwargs):
    """简单计时（不依赖 profiler），作为 baseline"""
    times = []
    # 预热
    for _ in range(5):
        op_func(**kwargs)
    
    for _ in range(repeats):
        elapsed, _ = op_func(**kwargs)
        times.append(elapsed)
    
    avg = sum(times) / len(times)
    min_t = min(times)
    max_t = max(times)
    return {"avg_ms": avg*1000, "min_ms": min_t*1000, "max_ms": max_t*1000, "times_ms": [t*1000 for t in times]}

# ============ 主流程 ============

if __name__ == "__main__":
    output_dir = "/root/projects/profiling/data"
    os.makedirs(output_dir, exist_ok=True)
    
    operators = {
        "matmul_1024": lambda: matmul_op(1024, device),
        "matmul_2048": lambda: matmul_op(2048, device),
        "conv2d": lambda: conv2d_op(device),
        "linear": lambda: linear_op(device),
        "softmax": lambda: softmax_op(device),
        "layernorm": lambda: layernorm_op(device),
    }
    
    results = {}
    
    # 1. 简单计时
    print("\n========== 简单计时 Baseline ==========")
    for name, op in operators.items():
        stats = run_simple_timing(op, name)
        results[name] = stats
        print(f"  {name}: avg={stats['avg_ms']:.3f}ms, min={stats['min_ms']:.3f}ms, max={stats['max_ms']:.3f}ms")
    
    # 保存计时结果
    timing_path = os.path.join(output_dir, "timing_results.json")
    with open(timing_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n计时结果已保存: {timing_path}")
    
    # 2. Profiling 采集
    print("\n========== Profiling 采集 ==========")
    for name, op in operators.items():
        print(f"  采集 {name} ...")
        try:
            elapsed = run_with_profiling(op, name, output_dir)
            print(f"    {name} profiling 完成, 耗时 {elapsed*1000:.3f}ms")
        except Exception as e:
            print(f"    {name} profiling 失败: {e}")
    
    print(f"\nProfiling 数据已保存: {output_dir}")
    print("完成！")
