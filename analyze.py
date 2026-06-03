"""
解析 profiling 数据，生成分析报告
"""
import json
import os
import glob
from datetime import datetime

def parse_timing_results(data_dir):
    """解析计时结果"""
    timing_path = os.path.join(data_dir, "timing_results.json")
    if not os.path.exists(timing_path):
        return None
    with open(timing_path, "r") as f:
        return json.load(f)

def parse_profiling_traces(data_dir):
    """解析 profiler 生成的 trace 文件"""
    traces = {}
    for op_dir in glob.glob(os.path.join(data_dir, "*")):
        if not os.path.isdir(op_dir):
            continue
        op_name = os.path.basename(op_dir)
        # 查找 .json trace 文件
        json_files = glob.glob(os.path.join(op_dir, "**", "*.json"), recursive=True)
        if json_files:
            traces[op_name] = json_files
    return traces

def analyze_npu_events(trace_path):
    """从 trace JSON 中提取 NPU 算子事件"""
    try:
        with open(trace_path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        return None

    events = data if isinstance(data, list) else data.get("traceEvents", [])
    
    npu_events = []
    for evt in events:
        if evt.get("cat") in ["npu_op", "NPU", "Kernel", "kernel"]:
            npu_events.append({
                "name": evt.get("name", "unknown"),
                "dur_us": evt.get("dur", 0),
                "cat": evt.get("cat", ""),
                "pid": evt.get("pid", 0),
                "tid": evt.get("tid", 0),
            })
    return npu_events

def generate_report(data_dir, output_path):
    """生成 Markdown 分析报告"""
    timing = parse_timing_results(data_dir)
    traces = parse_profiling_traces(data_dir)
    
    lines = []
    lines.append("# NPU Profiling 分析报告")
    lines.append("")
    lines.append(f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 设备: Ascend 910B3 (NPU:0)")
    lines.append(f"- 数据目录: {data_dir}")
    lines.append("")
    
    # 1. 计时结果
    if timing:
        lines.append("## 1. 算子耗时统计")
        lines.append("")
        lines.append("| 算子 | 平均耗时(ms) | 最小耗时(ms) | 最大耗时(ms) |")
        lines.append("|------|-------------|-------------|-------------|")
        for name, stats in timing.items():
            lines.append(f"| {name} | {stats['avg_ms']:.3f} | {stats['min_ms']:.3f} | {stats['max_ms']:.3f} |")
        lines.append("")
        
        # 耗时排序
        lines.append("### 耗时排名（从慢到快）")
        lines.append("")
        sorted_ops = sorted(timing.items(), key=lambda x: x[1]['avg_ms'], reverse=True)
        for i, (name, stats) in enumerate(sorted_ops, 1):
            lines.append(f"{i}. **{name}**: {stats['avg_ms']:.3f}ms")
        lines.append("")
    else:
        lines.append("## 1. 算子耗时统计")
        lines.append("")
        lines.append("> 未找到 timing_results.json，跳过")
        lines.append("")
    
    # 2. Profiling Trace 分析
    if traces:
        lines.append("## 2. Profiling Trace 分析")
        lines.append("")
        for op_name, json_files in traces.items():
            lines.append(f"### {op_name}")
            lines.append("")
            for jf in json_files:
                npu_events = analyze_npu_events(jf)
                if npu_events:
                    lines.append(f"Trace 文件: `{os.path.basename(jf)}`")
                    lines.append(f"NPU 算子事件数: {len(npu_events)}")
                    lines.append("")
                    # 按耗时排序取 top10
                    sorted_events = sorted(npu_events, key=lambda x: x['dur_us'], reverse=True)
                    lines.append("| 排名 | 算子名 | 耗时(μs) | 类别 |")
                    lines.append("|------|--------|----------|------|")
                    for i, evt in enumerate(sorted_events[:10], 1):
                        lines.append(f"| {i} | {evt['name']} | {evt['dur_us']:.1f} | {evt['cat']} |")
                    lines.append("")
                else:
                    lines.append(f"Trace 文件: `{os.path.basename(jf)}` (无可解析的 NPU 事件)")
                    lines.append("")
    else:
        lines.append("## 2. Profiling Trace 分析")
        lines.append("")
        lines.append("> 未找到 profiling trace 数据，跳过")
        lines.append("")
    
    # 3. 建议
    lines.append("## 3. 优化建议")
    lines.append("")
    if timing:
        slowest = max(timing.items(), key=lambda x: x[1]['avg_ms'])
        lines.append(f"- 最耗时算子: **{slowest[0]}** ({slowest[1]['avg_ms']:.3f}ms)")
        lines.append("- 建议关注该算子的内存访问模式和计算密度")
        lines.append("- 可尝试使用 NPU 融合算子（如 FlashAttention 替代 Softmax+Matmul）")
        lines.append("- 使用 msprof 工具做更详细的硬件级分析")
    else:
        lines.append("- 无计时数据，无法给出具体建议")
    lines.append("")
    
    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    
    return report

if __name__ == "__main__":
    data_dir = "/root/projects/profiling/data"
    report_path = "/root/projects/profiling/report.md"
    
    report = generate_report(data_dir, report_path)
    print(f"报告已生成: {report_path}")
    print(report)
