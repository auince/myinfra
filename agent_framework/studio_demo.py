"""Temporary example session in the same on-disk format as live runs."""

import json
import time

from .director_chat import append_message, mark_guidance_applied

EXAMPLES = [
    ("YOLO", "yolo", "检测后处理融合", "ultralytics/utils/ops.py", 184, .312),
    ("LLM_9B", "transformers", "长上下文解码", "transformers/cache_utils.py", 98, .184),
    ("LLM_4B", "transformers", "KV 缓存复用", "transformers/generation/utils.py", 167, .256),
    ("GRPO", "grpo", "训练显存优化", "trl/kernels/logprob_entropy.py", 81, .206),
    ("vLLM", "vllm", "连续批处理", "vllm/v1/worker/gpu_model_runner.py", 197, .368),
]
# Node, parents, layer, fraction of final gain, optimization hypothesis
BRANCHES = [
    ("A1", ["base"], 1, .22, "复用请求缓冲区"),
    ("A2", ["base"], 2, .36, "跳过重复的形状检查"),
    ("A3", ["base"], 2, -.12, "提前转换张量布局"),
    ("A4", ["base"], 3, None, "静态捕获动态输入"),
    ("B1", ["A1"], 3, .54, "合并相邻的数据搬运"),
    ("B2", ["A2"], 4, .48, "融合索引与掩码计算"),
    ("B3", ["A2"], 4, .01, "批量生成中间索引"),
    ("B4", ["A1"], 3, .02, "延迟张量分配"),
    ("C1", ["B1", "B2"], 4, .78, "合并缓冲区复用与掩码融合"),
    ("C2", ["B2"], 5, .5, "单次遍历执行归约"),
    ("D1", ["C1"], 5, 1., "复用连续内存并移除临时副本"),
    ("D2", ["C1", "C2"], 6, .88, "调整线程块与访存对齐"),
]


def write(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def trace(path, label, ts, idx, payload):
    folder = path / "api-traces" / label
    model = "astra" if label.startswith("director") else "astra-mini"
    duration = 2300 + idx * 983 % 5729
    usage = dict(total_tokens=3600 + idx * 53, output_tokens=890 + idx * 27, reasoning_tokens=390 + idx * 18)
    write(folder / "api-trace/summary.json", dict(model=model, status="completed", usage=usage,
          start_ns=int(ts * 1e9), first_text_ns=(190 + idx * 39) * 10**6, duration_ns=duration * 10**6))
    write(folder / "proposal.json", dict(text=json.dumps(payload), response_model=model))


def build_demo(root, examples=EXAMPLES, gpu="NVIDIA L40"):
    now = int(time.time())
    start = now - len(examples) * len(BRANCHES) * 60
    leases = []
    for j, (name, pilot, route, file, rate, gain) in enumerate(examples):
        path = root / name
        work = dict(min_speedup=1.02, branches_per_wave=3)
        write(path / "env_snapshot.json", dict(track=pilot, workload=work,
              gpus=dict(devices=[dict(name=gpu)] * 2)))
        rows, lineage = [], {"base": dict(parent_ids=[])}
        for i, (node, parents, level, fraction, hypothesis) in enumerate(BRANCHES, 1):
            ts = start + ((i - 1) * len(examples) + j) * 60
            # Distinct curves while keeping the same comparable final checkpoint.
            if fraction and .1 < fraction < 1:
                fraction *= 1 + .05 * ((i * (j + 1) % 7) - 3)
            speed = round(1 + gain * fraction, 4) if fraction is not None else None
            status = "INVALID" if speed is None else "REJECT" if speed < 1.02 or node == "D2" else "PASS"
            reasons = [] if status == "PASS" else ["shape_mismatch" if speed is None else
                       "baseline_drift" if node == "D2" else "insufficient_speedup"]
            threshold = 1.005 if level < 4 else 1.01
            values = dict(baseline_metric=rate, candidate_metric=round(rate * speed, 2) if speed else None,
                          rollback_metric=round(rate * 1.004, 2), metric_unit="fps" if not j else "tok/s",
                          correctness_ok=speed is not None, iou_match=.9998 if not j and speed else None,
                          baseline_drift=.004, status=status, speedup=speed, reasons=reasons)
            confirm = status == "PASS" or node == "D2"
            first = dict(values, status="PASS", speedup=round(speed + .008, 4), reasons=[],
                         candidate_metric=round(rate * (speed + .008), 2)) if confirm else values
            if node == "D2":
                values.update(baseline_drift=.163, rollback_metric=round(rate * 1.163, 2))
            lineage[node] = dict(parent_ids=parents, metadata=dict(layer=f"L{level}"))
            reason = f"{route}，从 {' + '.join(parents)} 验证「{hypothesis}」"
            diagnosis = {"PASS": "两阶段均通过，回滚稳定，输出符合精度要求。",
                         "INVALID": "动态维度与捕获形状不匹配，未执行复验。",
                         "REJECT": "复验基线漂移超过容差。" if confirm else "初筛未达到动态提速门槛。"}[status]
            row = dict(node_id=node, round=i, wave=i, ts=ts + 55, name=hypothesis, parent_ids=parents,
                       layer=f"L{level}", director_reason=reason, files=[file], diagnosis=diagnosis,
                       rationale=hypothesis + "，减少热路径上的内存分配与同步。", screen_threshold_used=threshold,
                       stage1_screen=first, stage2_realistic=values if confirm else None, **values)
            rows.append(row)
            trace(path, f"director_{i:04}", ts, i, dict(action="branch", parent_id=parents[0], reason=reason,
                  branches=[dict(focus=route, hypothesis=hypothesis, instructions="保持输出等价并复测短序列")]))
            trace(path, f"optimizer_{node}_turn_1", ts + 7, i, dict(action="read", file=file,
                  start_line=30 + i, end_line=92 + i))
            trace(path, f"optimizer_{node}_turn_2", ts + 16, i, dict(name=hypothesis, file_edits={
                  file: [dict(old="x = x.clone().contiguous()", new="x = x.contiguous()")]}))
            leases.append(dict(task_id=name, node_id=node, event="completed", at=ts + 55,
                               started_at=ts + 20 + (j * i) % 12, finished_at=ts + 55, devices=["0", "1"],
                               label="stage2_realistic" if confirm else "stage1_screen"))
        if name in ("YOLO", "I2_YOLO_COCO"):
            lineage["E1"] = dict(parent_ids=["D1"], metadata=dict(layer="L5", hypothesis="复验连续内存布局"))
        write(path / "lineage.json", dict(task_id=name, nodes=lineage))
        (path / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(path / "monitor.json", dict(status="completed" if j == 3 else "running", technical_route=route,
              active_layer=f"L{[5, 4, 5, 6, 6][j]}", best_node_id="D1", best_speedup=round(1 + gain, 4),
              time_budget=dict(target_s=7200, elapsed_s=[4620, 3260, 5124, 7110, 5990][j])))
        msg = append_message(path, "user", "优先复用已有缓冲区，保持输出等价。")
        mark_guidance_applied(path, [msg["id"]], round_idx=11, node_id="D1")
        append_message(path, "director", f"{name} 的 D1 已通过复验，当前提速 {1+gain:.3f}×。",
                       kind="chat", status="answered")
    leases.append(dict(task_id=examples[0][0], node_id="E1", event="dispatched", at=now - 4,
                       label="stage1_screen", devices=["0", "1"]))
    write(root / "scheduler_summary.json", dict(completed=len(leases) - 1))
    (root / "scheduler_journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in
                                                       sorted(leases, key=lambda x: x["at"])))


def build_demo_fleet(root):
    machines = [
        ("fhy4090", "RTX 4090", 24564, 450, [(94, 379, 21470, 73), (81, 315, 18340, 68)],
         [("T1_GRPO_4B", *EXAMPLES[3][1:]), ("I1_vLLM_4B", *EXAMPLES[4][1:])]),
        ("newmeng2", "RTX 4070 Ti SUPER", 16376, 285, [(87, 242, 13712, 66), (2, 19, 412, 37)],
         [("T2_SFT_LoRA", "transformers", "低秩微调", "peft/lora.py", 149, .243),
          ("I3_Embed_BEIR", "transformers", "向量检索", "modeling.py", 310, .192)]),
        ("newmeng3", "TITAN Xp", 12288, 250, [(75, 201, 9850, 78), (91, 229, 11240, 82)],
         [("I2_YOLO_COCO", *EXAMPLES[0][1:]), ("T3_ResNet18_Food101", "resnet", "图像分类",
                                               "resnet.py", 208, .159)]),
    ]
    fleet = {}
    for index, (name, model, total, limit, samples, examples) in enumerate(machines):
        session = root / name / "Demo"
        if not session.exists():
            build_demo(session, examples, model)
            if name == "newmeng2":
                write(session / "I3_Embed_BEIR/quota_freeze.json",
                      dict(frozen=True, reason="insufficient", probe_count=4, backoff_s=480,
                           next_probe_at=int(time.time()) + 480))
        gpus = [dict(index=i, name=model, util=u, power=p, limit=limit, used=m, total=total, temp=t)
                for i, (u, p, m, t) in enumerate(samples)]
        fleet[name] = session, dict(gpus=gpus, latency_ms=12 + index*17,
                                    disk=[dict(total=2**40, free=(375 + index*143)*2**30)])
    return fleet
