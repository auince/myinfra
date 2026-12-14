# 登记一次本地优化试验

每份 WorkloadSpec 固定一组可比较的运行条件。站点和负载的修订号一经登记，同一编号就不能对应新的内容。建议把通用的原始引擎版本放在 `engine_refs`，本次实际运行的候选提交和编译产物放在结果的 `provenance`，保留对原版的引用。

## 给新任务固定输入和指标

已有的文本生成与训练样例继续使用字符串主指标。检测、分割和生成等任务可以用 `task_profile` 描述专门的测试条件。下面是补到已有推理 WorkloadSpec 的字段示意，摘要须换成真实值。

```python
spec.update(
    model_ref="detector-small@r1",
    engine_refs={"execution": torch_ref},
    replay_ref=dataset_manifest_ref,
    timing_boundary="image_decode_to_boxes_after_nms",
    primary_metric={"name": "images_s", "higher_is_better": True},
    quality_plan_ref=evaluation_ref,
    task_profile={
        "model_source": source_at_revision,
        "weights_sha256": weights_manifest_sha256,
        "task": "detection",
        "inputs": {"height": 640, "width": 640, "resize": "letterbox"},
    },
)
registry.register_site_profile(site)
frozen = registry.register_workload_spec(spec, require_site=True)
result["workload_ref"] = frozen["workload_ref"]
result["provenance"]["workload_sha256"] = frozen["digest"]
result["inference"]["images_s"] = measured_images_per_second
registry.record_benchmark_result(result, require_refs=True)
```

- 固定模型来源及修订，单文件用权重 SHA-256，多分片用按路径排序且包含每片文件摘要的清单 SHA-256。输入特征和精度、批量、计时边界、回放集、质量规则一起进入负载摘要。改变其中任一项须使用新负载标识或新修订。
- 交互分割把提示数量和图像编码是否已缓存写入 `inputs`，主指标可设为 `{"name": "mask_latency_ms", "higher_is_better": false}`。文生图应冻结图像尺寸、采样器和步数。指标放在与 `kind` 同名的结果字段内。
- 运行器负责核验真实文件与输入，并把实际执行的负载摘要写入结果。登记器只校验元数据与本地登记工件，无法从填入的摘要推断实际运行了哪个模型。

## 读取结果

使用 `compare_runs(baseline_id, candidate_id)` 读取 `comparable` 和 `reasons`。两条运行须分别登记并关联已登记的站点与工作负载。候选结果填有 `comparison_run_id` 时，须与所选基线一致。工作负载快照有差异、设备不一致、计时边界改变、编译缓存状态不同、窗口离散率超过 10%、裁判未通过或 `real_path_passed` 为 `false` 时，保留各自的原始值，差值和加速比均为空。已设置 `slo` 的推理负载须有 `slo_passed: true`。

比较结果只描述两条记录的差异。发布前还须独立复验原版、候选、原版，确认端到端质量和回滚。旧样例可以脱离登记库做格式测试。正式采集应启用 `require_refs=True`。失败、取消和阻塞可缺少实测值，不能同时声明通过。失败记录提供 `workload_sha256` 时也须匹配登记的负载摘要。

`put_artifact` 返回的对象可放入 `evidence_refs`。含 `artifact_id` 的本地引用在严格登记和重新比较时均复核文件内容和元数据。字符串形式的外部引用仍按历史格式保留，须由独立的证据审计器另行核实。

## 在本地重放登记样例

在仓库根目录，用项目的 Python 3.11 环境运行。

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_benchmark_contract.py -k test_replay_inference -v
.venv/bin/python -B -m unittest discover -s tests -p test_benchmark_contract.py -k test_replay_training -v
```

两项分别用合成数据创建临时登记库，存入站点、工作负载、基线、候选和带 SHA-256 的工件。重新打开 SQLite 后验证原始记录、幂等登记凭据和工件摘要，再比较推理的 `output_tok_s` 或训练的 `effective_completion_tok_s`。命令只检验登记与比较流程，实机验证按试点验收流程执行。
