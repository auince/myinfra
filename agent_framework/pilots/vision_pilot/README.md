# Vision Pilot

[实现入口](pilot.py)用同一份输入依次测量基线、候选、再次运行的基线（B-C-B）。
先检查两次基线是否稳定，再结合输出正确性和加速比判断候选。

## 运行示例

使用 Python 3.10 或更高版本，在仓库根目录执行合成 CPU 测试：

```sh
python -m agent_framework.pilots.vision_pilot.pilot --demo
```

示例用休眠模拟推理，返回相同的检测框。查看 JSON 中的 `status` 和
`reasons`，再对照 `baseline`、`candidate`、`rollback` 三组测量。
实际耗时随调度变化。省略 `--demo` 时只打印帮助。

## 接入单输入模型

```python
from agent_framework.pilots.vision_pilot.pilot import VisionWorkloadSpec, evaluate_bcb

spec = VisionWorkloadSpec("detector", min_speedup=1.05)
verdict = evaluate_bcb(spec, baseline_fn, candidate_fn, inputs, detection_mode=True)
print(verdict.status, verdict.speedup, verdict.reasons)
```

调用方提供两个接收单个 `inputs` 的函数和实际输入。
`VisionWorkloadSpec` 必填 `model_name`，默认 `input_shape=(1, 3, 640, 640)`、
`dtype="fp16"`。这些字段描述工作负载，调用方负责构造输入和转换类型。

## 单次基准测试

`benchmark_callable(fn, inputs, *, warmup=3, repeats=10, sync_fn=None)`
返回 `(VisionMeasurement, 最后一次输出)`。预热次数须非负，采样至少一次。
每次采样前后调用同步函数。CUDA 输入默认用 PyTorch 同步所在设备。

- `sample_ms` 保存每次耗时，`p50_ms` 为中位数，`p95_ms` 取升序第 ⌈0.95 × repeats⌉ 项。
- `fps` 按批量大小 × 1000 / p50_ms 计算，批量大小优先取输入首维。
- `device` 记录设备，`output_digest` 在计时结束后对最后一次输出计算 SHA-256。

## B-C-B 判定

`evaluate_bcb` 对三轮使用相同的预热和采样次数，返回 `VisionVerdict`。

1. **漂移**：两次基线 p50 的绝对差除以首次基线 p50，严格大于 15% 时
   记录 `baseline_drift`，优先判为 `INVALID`。恰好 15% 不触发。
2. **数值**：按原顺序比较首次基线与候选的输出快照，要求形状一致、数值有限，
   且逐元素满足 `abs(ref - cand) <= max_abs_err + max_rel_err * abs(ref)`。
   两项容差默认均为 `1e-2`。失败记录 `numeric_mismatch`。
3. **检测框**：仅在 `detection_mode=True` 时追加匹配检查。匹配率低于
   `min_iou_match`（默认 0.95）记录 `detection_iou_mismatch`。
4. **加速比**：取两次基线 p50 的算术平均值除以候选 p50。
   低于 `min_speedup`（默认 1.05）记录 `insufficient_speedup`。

基线稳定时，有失败原因判为 `REJECT`，否则为 `PASS`。
`correctness_ok` 只反映数值和已启用的检测框检查。

## 检测框匹配

输入为平铺的 N×6 行，每行是 `[x1, y1, x2, y2, score, class_id]`。
`box_iou` 按连续 XYXY 坐标计算交并比，退化框或非有限坐标得 0。
`compare_detections` 只考虑同类且 IoU ≥ `iou_threshold`（默认 0.5）的框对，
按 IoU 降序贪心一对一匹配。匹配数除以两侧较大的框数，多检和漏检都会扣分。
两侧均为空时匹配率为 1。即使匹配率为 1，行顺序变化仍可能导致数值检查失败。
