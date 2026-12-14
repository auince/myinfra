# 本机数值证据

Python 3.11 标准库。API 与原生 Codex 可由集成层共用 `agent_framework.numerics` 导出的函数。CLI 只解析参数、读写 JSON 和映射退出码。模块不加载模型、运行外部命令、写账本或签发最终结论。

## 九个命令的正反例

从仓库根目录复制以下整段到 Bash 或 zsh。它新建临时目录、生成 CPU 合成观测，再从该目录运行。每条命令把实际 JSON 写入同名日志，逐条核对退出码。最后一行输出样本和日志目录。

```sh
(
  set -eu
  root=$PWD
  dest=$(mktemp -d "${TMPDIR:-/tmp}/infra-numerics.XXXXXXXX")
  exe=$(command -v python3.11)
  "$exe" -B -S -P tests/numerics_examples.py "$dest"
  cd "$dest"
  numerics_example() {
    expected=$1
    label=$2
    shift 2
    actual=0
    env -i HOME="$dest" TMPDIR="$dest" PYTHONPATH="$root" \
      "$exe" -B -S -P -m agent_framework.numerics "$@" > "$label.log" || actual=$?
    printf '%s expected=%s actual=%s\n' "$label" "$expected" "$actual"
    test "$expected" -eq "$actual"
  }
  numerics_example 0 record record --input ref.json --sketch-dim 8 --dtype-trace trace.json --math-mode strict --out record.json
  numerics_example 3 no-grad record --input broken.json
  numerics_example 3 wrong-mode record --input ref.json --math-mode tf32
  steps=(--reference record.json --repeat repeat.json --plan plan.json --variant v1.json --variant v2.json --control)
  numerics_example 0 calibrate calibrate "${steps[@]}" control.json --out cal.json
  numerics_example 2 weak-control calibrate "${steps[@]}" weak.json
  numerics_example 0 loo loo "${steps[@]}" control.json
  numerics_example 2 weak-loo loo "${steps[@]}" weak.json
  numerics_example 3 corrupt-loo loo "${steps[@]}" broken.json
  numerics_example 0 compare compare --calibration cal.json --candidate good.json
  numerics_example 2 workload compare --calibration cal.json --candidate wrong.json
  numerics_example 3 fp64-needed compare --calibration cal.json --candidate bad.json
  numerics_example 0 selftest selftest --calibration cal.json
  numerics_example 3 no-calibration selftest --calibration plan.json
  numerics_example 0 traj-freeze traj-freeze --ref-dir ref --repeat-dir repeat --spec spec.json --out frozen.json
  numerics_example 3 wrong-step traj-freeze --ref-dir wrong --repeat-dir repeat --spec spec.json
  numerics_example 2 drift traj-freeze --ref-dir ref --repeat-dir good --spec spec.json
  numerics_example 0 traj-compare traj-compare --cand-dir good --frozen frozen.json
  numerics_example 2 shift traj-compare --cand-dir bad --frozen frozen.json
  trajectory=(--ref-dir ref --repeat-dir repeat --spec spec.json --variant-dir v1 --control-dir)
  numerics_example 0 traj-loo traj-loo "${trajectory[@]}" control
  numerics_example 2 weak-trajectory traj-loo "${trajectory[@]}" weak
  numerics_example 3 nan-control traj-loo "${trajectory[@]}" broken
  numerics_example 0 tost tost --diffs zero.json --delta 2
  numerics_example 2 bias tost --diffs bias.json --delta 2
  numerics_example 3 uncertain tost --diffs unclear.json --delta 2
  printf '%s\n' "$dest"
)
```

独立测试用 `python3.11 -B -S -m unittest discover -s tests -p 'test_numerics*.py' -v`。测试从不同工作目录启动九个子命令并断言 JSON 内容。数值例子的偏移、下限、精度记录和控制臂由 `tests/numerics_examples.py` 构造，没有测量真实训练过程。

## 接口和状态

每次命令在 stdout 输出一个严格 JSON 对象，`--out FILE` 另存同一结果。拒绝重复 JSON 键、非有限数、损坏记录和未知参数。输入和输出应使用独立路径，失败时不得复用旧文件。按 #15 的 0=PASS、2=INCORRECT、3=ERROR 映射。议题未单列未判定码，暂将无法给出二值结论归入 3，并保留细分状态。

| 退出码 | 本模块含义 |
| --- | --- |
| 0 | 已生成记录或冻结数据，或指定的数值检查为 `equivalent` / 校准、自测为 `PASS` |
| 2 | 有效测量为 `different`，或复录、校准、负向自测为 `INCORRECT` |
| 3 | 读取、参数、结构、身份错误为 `status=ERROR`，证据不足为 `inconclusive`，方向可疑为 `suspicious`。应保留各自原因 |

服务端传入受控路径或 JSON 数据，捕获无效样本的 `ValueError`、文件及数值异常。调用方保管独立记录与冻结摘要。内嵌 SHA-256 只能发现意外更改，无法证明输入来自真实进程或已获得批准。各项证据分开保留，禁止把退出码、`status` 或 `verdict` 直接作为正式验收状态。

### 单步

- `record(data, sketch_dim=None, dtype_trace=None, math_mode=None)` 的关键字参数 `sketch_dim` 启用稀疏 CountSketch。可通过 `--dtype-trace FILE` 指定独立的预期精度表、`--math-mode MODE` 指定预期数学模式，逐条核对，观测仍必须由采集端提供。对已采集的 CPU 数值按小端字节计算 SHA-256，明确拒绝隐式舍入。保留原始值供重算，摘要和草图均不替代误差核对。未提供 GPU pinned 异步采集。
- 输入包含 `run_id, kind, samples`。每行有 `case_id, seed, step, metadata, tensors`。张量按 `dtype, shape, values` 给出展平数组。训练 `training` 必须有 `loss, grad, delta, optim`，推理 `inference` 必须有 `greedy, logprob`。可额外携带精确核对的张量。训练的浮点观测按 BF16 或 FP32，优化器状态按 FP32，greedy token ID 为 int64。
- 元信息逐项精确核对 `input_id, rng, order, config, cache, math_mode, workload, dtype_trace, quantized` 及扩展字段。工作量至少列出 `tokens` 及训练的 `per_rank_batch` 或推理的 `requests`。本试点要求禁量化、权重和激活 BF16、归约 FP32、训练优化器 FP32 或推理 KV 为 BF16。服务应提供固定前缀、历史、采样和输入身份以及真实精度轨迹。
- `calibrate(reference, repeat, variants, controls, plan)` 与 `loo(...)` 接受原始或已录制的对象。要求不同运行 ID、独立基线逐比特复录、非空两类臂和计划规定的有序用例 × 种子 × 步号。单步留一需要至少两个合法变体，每次移除一个，以其余变体形成包络，再测被移除的变体和全部控制。单步与轨迹校准均可通过 `control_lr_factor` 指定控制臂学习率倍数，只允许控制臂按此倍数精确改变 `config.lr`。校准仅测量目标门对有效扰动的敏感性。
- 计划必须显式选 `metric=max_abs`、`target`、`stand_in` 和逐张量 `floors`。对于每个配对位置，合法变体最大绝对误差的最大值为包络。按项目 docs/02 §3.2，loss 用 `max(2 × envelope, floor)`，grad 用 `max(3 × envelope, floor)`。按 docs/01 §3，推理 logprob 用两倍包络和余弦相似度 ≥ 0.9995，下限只接受 0。零范数未判定。其余张量检查字节一致性。示例中的下限和误差度量没有正式批准含义。
- `compare(calibration, candidate, stand_in=..., fp64=...)` 读取全部校准臂重算包络和报告。校准与留一结果相互独立，需分别审查。计划要求替身时，独立替身必须先逐比特匹配。训练数值越界后，支持单独提供同结构、同输入的全 FP64 观测以报告到参考和候选的距离。缺少 FP64 或仲裁规则时保留未判定。`selftest(calibration)` 在完整记录的副本上分别删除梯度或 greedy、改随机流、配置、顺序、工作量、数学模式及 dtype，要求实际命中对应错误。

### 轨迹与统计

- `traj_freeze(ref_dir, spec_path_or_dict, out_path=None, k=2, repeat_dir=...)` 读取专用目录中的 `numerics-trajectory@1` 文件。每个用例和种子对应一份文件。登记规则要求 `run_id, metadata` 和独立复录。端点可选命名值、指定步、末步、均值、末 n 步均值、极值。显式步号必须唯一递增，正向索引不回退。冻结结果包含独立重算所需的参考观测。旧冻结文件缺少这些字段，需要重新生成。
- `traj_compare(cand_dir, frozen_path, alpha=0.05, final=False)` 复核冻结结构、摘要、完整网格、步号、端点和元信息。`final` 仅记录请求。显式 `paired_3sigma` 对每个配对种子的绝对偏差检查 ≤ 3 倍参考样本标准差，零方差时要求偏差为零。显式 `paired_delta` 要求六个完整配对、包含三枚 `initial_seeds`、以及每个端点预登记的 `deltas`，逐对检查 ≤ δ。这里仅验证已提供的扩展观测，未自动触发扩种子或证明扩展前后属于同一实验。逐种子口径需由制定者确认。
- `traj_loo(ref_dir, variant_dirs, control_dirs, spec_path_or_dict, repeat_dir=...)` 每次去掉同一个种子的所有用例，用剩余子集重新计算 3σ。合法变体每折所有配对均需满足边界，每个有效控制臂每折需使指定目标出现越界。多个端点时显式指定 `target`，多用例以 `case_id:名称` 标识。坏样本直接报错。未指定 `rule` 时只提供原有配对 TOST 诊断，数值门保持未判定。
- `tost(diffs, delta, alpha=0.05, higher_is_better=None)` 对至少两项有限的候选减参考差值执行双单侧检验，区间为开区间。轨迹中该诊断沿用 `max(k × σ, 1e-12)`，默认 k=2，单列 `tost_verdict`，不替代 3σ 或 δ。配对 t 检验在零方差时给出 `t=null` 和原因。单侧 95% 非劣界继续使用 `paired_noninferiority_ci95`，由上层提供各任务预登记幅度。

以上结果只描述提交的数值证据。真实双录、代码及目标核命中核查、隐式降精度审查、真实 FP64 仲裁和独立验收仍由相应工作流负责。`compare.observed_impact` 仅在工作量改变或训练采样顺序、指定超参改变时给出 N5 或 N4 的局部证据，其余场景保留空等级和缺证原因。没有自动认定 N0–N3、签发认证或计算性能收益。
