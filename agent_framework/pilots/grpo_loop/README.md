# Qwen3-4B 的 GRPO 性能评测

## 调用流程

`loop.py` 组织候选改动，`evaluator.py` 在独立进程中调用 `bench_driver.py`。
驱动从当前 Python 环境导入 TRL，将一次运行的结果写入 `--out` 指定的 JSON 文件。
对比基线和候选版本时，先核对 `trl_file`，确认加载了预期的源码目录。

## TRL 优化目标

| 文件 | 关注点 |
| --- | --- |
| `chunked_logprob.py` | 分块计算选中 token 的对数概率，降低显存峰值 |
| `logprob_entropy.py` | 对数概率与熵计算中的重复访存 |
| `chunked_divergence.py` | 分块散度计算与反向传播 |
| `weight_transfer.py` | 训练与推理引擎间的权重同步 |
| `grpo_trainer.py` | 生成、奖励、损失及参数更新的整体耗时 |

## 从仓库根目录运行优化循环

```bash
python3 -m agent_framework.pilots.grpo_loop.loop --run artifacts/grpo-01 \
  --config ~/.config/myinfra --trl-repo /path/to/trl --python /path/to/train/bin/python \
  --mode kernel-bench --devices 0,1 --kernel auto --max-rounds 6 \
  --targets trl/kernels/chunked_logprob.py,trl/kernels/logprob_entropy.py

scripts/run_grpo_l40.sh --dry-run artifacts/l40-01
scripts/run_grpo_l40.sh artifacts/l40-01
```

启动真实 Astra 请求的 Python 需支持 `tomllib`（Python 3.11+）。每次使用新目录。运行结束时打印 JSON 摘要并写入 `summary.json`，每次 Astra 请求的提案或错误类型保存在 `traces/`。
启动时会尝试写入仅当前用户可读写的 `env_snapshot.json`，记录主机、设备、运行时、代码版本和训练参数。合成任务和传入 `run_trial_fn` 的测试跳过外部探测。
`--targets` 限制发送和可修改的文件，省略时使用所有存在的允许文件。
`--kernel` 提示 Astra 优化方向，评测器支持该字段时也会收到此参数。离线演示可单独用 `--demo`。

L40 脚本默认只评测上述两个内核文件。省略目录时自动生成带时间戳的路径。
`--dry-run` 只打印命令。实际运行前等待所选卡各自显存占用低于 500 MiB。
可用 `MYINFRA_GRPO_DEVICES`（默认只接受 `0`、`1`、`0,1`）、`MYINFRA_GRPO_MODE` 和 `MYINFRA_GRPO_TARGETS` 覆盖默认值。
其他主机可显式放开设备限制，例如 `MYINFRA_GRPO_ALLOW_ANY_DEVICES=1 MYINFRA_GRPO_DEVICES=2,3 scripts/run_grpo_l40.sh --dry-run`。
卡号必须是互不重复的非负整数。每卡批量默认为使总批量能被 `MYINFRA_GRPO_NUM_GENERATIONS` 整除的最小正整数。通过 `MYINFRA_GRPO_BATCH_SIZE` 指定每卡批量时也须满足整除条件。

## 单独运行评测驱动

```bash
DRIVER=agent_framework/pilots/grpo_loop/bench_driver.py
python3.11 "$DRIVER" --mode synthetic --out /tmp/mock.json
```

`synthetic` 只用标准库，固定种子可复现模拟指标，适合检查评测接口。

### 单卡快速筛选

```bash
CUDA_VISIBLE_DEVICES=0 python3.11 "$DRIVER" --mode kernel-bench --out /tmp/kernel.json
```

默认模式 `kernel-bench` 需要 PyTorch 和 TRL，无需模型权重。
在双 L40 主机上只用一张卡，另一张可独立运行基线，分别指定输出文件。
默认以 BF16 处理 8 条长度为 128 的序列，隐藏维度 2560，词表大小 151936。
先预热一次，再计时 4 次 LM Head 和分块对数概率的前向与反向传播。
启动日志显示实际调用的内核。若 TRL 未暴露兼容接口，驱动使用 PyTorch 实现。
回退时不能据此判断 TRL 内核改动的收益。CPU 路径只用缩小的 FP32 张量做检查。

### 双卡真实训练

准备本地 Qwen3-4B 模型和分词器、JSONL 数据，以及支持 GRPO 的 TRL 训练环境。
每行可用 `prompt`、`question` 或 `problem` 提供文本，例如 `{"question":"计算 2+3"}`。
按文件顺序取前 `max_steps × batch_size × world_size` 条有效提示，不足时循环补齐。

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$DRIVER" \
  --mode grpo-trainer --model-dir /models/Qwen3-4B --train-file /data/train.jsonl \
  --max-steps 4 --batch-size 2 --num-generations 4 --max-completion-length 128 \
  --seed 42 --out /tmp/trainer.json
```

每卡批量为 2，全局批量为 4，须能被每组生成数整除。
训练使用 BF16，按回答长度和公式格式在本地评分，关闭检查点保存和外部上报。
计时覆盖整个 `train()`，含生成和更新。默认配置不单独测试外部推理引擎的权重传输。

## 结果解读

仅 rank 0 写入 `grpo-bench/v1`，记录模式、设备、进程数和 TRL 路径。
`step_time_ms` 为平均步耗时，`peak_mem_mib` 为主进程所在卡的峰值已分配显存。
`tokens_per_s` 在内核模式按输入张量计数，训练模式优先使用 TRL 累计 token 数，
缺失时按平均回答长度估算生成量。只在同模式、同计数方式和相同参数下比较吞吐。
结合 `steps_completed`、`loss_curve` 和 `final_loss` 检查训练是否完成及损失是否异常。

### 异构站点的测量依据

在 `kernel-bench` 模式中，`--kernel auto` 根据本轮实际改动选择 chunked、entropy 或两者。三段测量使用同一目标，排除预热后逐项核对调用次数、导入文件摘要、设备、形状与精度。技能提示只在对应硬件和训练模式下启用。算子实验仅支持对已执行入口的结论。

在 `grpo-trainer` 模式中，驱动从独立目录导入待测 TRL，先核对原版来源和训练记录，再请求提案。对照和候选必须使用相同计数来源，缺测或非有限梯度都会阻止晋级。晋级比较使用父节点对应的吞吐口径并单独检查该口径的漂移。截止后不再开始新的咨询或测量组，已开始的三段测量继续收尾。
