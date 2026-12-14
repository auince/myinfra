# #18 外部候选验收的离线入口

独立进程核对一轮归档证据。即使全部核对成功，响应也只有 `status=offline_verified` 与 `production=blocked`。退出 0 仅表示本地回放一致。所有其他情况退出 2，调用者应读取 JSON。程序没有正式放行、执行候选命令、选设备、发起测量或写入 A0/B0 账本的能力。

行为依据为项目 [SOP §3.2](../../../docs/02_MULTI_AGENT_COLLAB_GUIDE.md)、[外部终审四步](../../../docs/04_HYBRID_AGENT_FRAMEWORK_DESIGN.md) 和用户给出的 ResearchBoost-Agent 固定版本 `f55512babed53dbe80f81c76eebcbf94b439b44a` 行为清单。本模块仅实现外部校验部分。

## 控制器边界

由可信控制器在优化者进程之外建立 `ExternalReview(private_root, assignment_sha256)`。优化者只能通过控制器交付候选或查本轮结果。两端复用相同接口，未在 MCP 增加工具。控制器负责鉴别调用者及尝试归属、禁止直接访问宿主文件系统、保持每次尝试独占的稳定工作根。在隔离成立前只使用合成数据。

| 调用 | 限制 |
| --- | --- |
| `review.submit(request)` | 严格接收下列四项。树为共享服务的 revision_id，配置为字节摘要，均不解释为文件路径。未知字段、缺项、跨轮请求或同 ID 不同意图均拒绝。 |
| `review.result(request_id)` | 只读当前指派的结果，重验已用文件与回执。不启动回放，不读取当前 FINAL 内容。 |
| `python -m agent_framework.harness.external --private DIR --assignment-sha256 DIGEST` | 仅限控制器，读取私有副本 `ws/FINAL.json`。可加 `--result ID` 只读，或用 `--previous OLD_DIR OLD_DIGEST` 核验修订重验。参数绝不能由模型指定。 |

```json
{
  "request_id": "submit-0",
  "tree": "r2",
  "config": "8845901db9928ab3466e62c2dd4abad55dc02af766d95950c5411f09074e919a",
  "latest_check_ref": "ev-normal-0"
}
```

上例使用合成配置的完整 SHA-256。下方样例生成器输出可直接复跑的四项值。真实部署须由控制器从受保护的指派记录取得摘要。用请求旁的一份同源 JSON 计算摘要没有鉴别作用。同一用户下的 0700 目录、散列和进程号都无法证明作业隔离或来源真实性。此程序验证可信端已固定的字节和关联关系，不能认证提供者的现场身份。

## 私有归档与判定顺序

完整、小型的构造实例见 [tests/external_case.py](../../../tests/external_case.py)。文件名和角色由控制器固定。测试夹具中的工作量、阈值、账户角色、时间戳、源码和构建字节均为合成示例。

1. **冻结与交接**。控制器从独立渠道固定 `assignment.json` 的原始字节 SHA-256。其 `scope` 包含 task、run、attempt、session、请求与普通检查 ID、来源角色、裁判清单摘要，以及原版、当时最佳、候选的多仓 commit/tree、修订、构建、复验代、proof、计时和源码、构建、配置字节摘要。`pins` 将记录用途映射到 `evidence/<sha256>`。记录的 `binding` 是 B0 `canonical_digest(scope)`，另有 `producer`、`purpose`、`payload`。原始字节逐项核验，不接受任意路径或可执行插件。
2. **防篡改**。复算 `harness/`、`ws/{bench,numerics,task}/` 的逐文件摘要，与 `harness/judge.sha256` 逐字节比对，另验外部固定摘要。排除清单自身和 `__pycache__` 目录，拒绝链接、特殊文件和额外文件。`harness/contract.json` 固定 WorkloadSpec、数据、计时计划、最低收益和当前校验代码摘要。发布侧的示例脚本文件只是冻结对象，程序不执行它们。
3. **开发证据**。[handoff.py](handoff.py) 核对 #19 `Service.call("task_status", {})` 的 data、`Inspector.inspect` 的原版、最佳和候选计时及普通检查记录。正常检查须以相同 revision、repos、build、proof 和负载指向最新有效计时。公开状态不含全部有效性信息，因此还需可信控制器提供 `latest={generation,timing_id,check_id}`。重测失败必须使旧记录失效。缺快照即阻断。普通、快速、构建自测及比较均无终审效力。
4. **三阶段与判定**。核对独立观察者的 baseline、candidate、rebaseline 顺序、互异进程、非重叠时段、载入版本及同一数据、负载、设备和裁判。仅在私有副本独占创建 `ws/task/final-evaluation`，退出清理。固定 #16 的 `run_bcb` 启动三个隔离解释器顺序读出归档观测，重算计时判定。回放 PID 与原始进程证据分开。还需满足冻结的最低收益。#15 的 `compare` 以冻结校准和同轮候选重新计算单步结果，逐项核对报告摘要。独立分级另需目标内核和精确元信息，N0 要求逐比特，N1 要求只读审核，N2 要求等舍入核对与负责人签批。空分级、N3 缺专门审查、N4 需单独负载均阻断，N5 拒绝。独立 check 必须绑定上述证据、最终模式、无跳过选项、零无效签名和一致的速度比。
5. **使用流程**。只在上一步通过后读取另一来源的路径报告及观察者摘要。训练要求第 2 步实际存盘的归档字节、状态清单和各状态证据，另一进程从同一摘要恢复并连续到第 3 步。推理要求成功请求区间重叠，同键缓存命中、失效、换代未命中和服务排空、资源释放。缺证不得认定流程完成。仅有明确的、已绑定的路径执行失败可返回一次 `repair=true`。同一控制器工作根、任务、会话和规则下提供新指派、新请求、计时和检查，第二次失败不再允许修复。没有自动调用优化者。
6. **结果与重验**。私有 `runs/final/` 下独占保存初次或修复回执，`latest/check.json` 和 `repaired/check.json` 仅保留对应的外部中间检查记录，不能据其 PASS 放行。重复请求返回原回执，不重复执行。修订重验另建私有根，以新 run 和新请求指向同一原版及候选，核对旧清单、`ws/task/judge_changes.md` 及负责人 change 记录。合同和校准须保持原字节。当前不受理门槛放宽。

| 状态 | 解释 |
| --- | --- |
| `offline_verified` | 仅合成回放一致，完全不授予生产资格 |
| `INCORRECT` | 数值或工作量不合格 |
| `no_benefit` | 计时没有收益或低于冻结目标 |
| `INVALID` | 非法、冲突或损坏的证据 |
| `ERROR` | 进程、路径或执行失败 |
| `blocked` | 依赖、证据、分级、审批缺失或无法判定 |

## 从仓库根复跑

仅有本分支时可运行完整专项，包含受控替身的正反例和真实命令行缺依赖拒绝。替身只在测试进程内注入。CLI 没有替身开关。

```sh
python3.11 -B -S -m unittest discover -s tests -p 'test_external_review.py' -v
python3.11 -B -S -m unittest discover -s tests
python3.11 -B -S -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

若本机已有独立交付的 #16 与 #15 固定对象，可将已提交版本导出到全新的临时目录，不切换分支，不安装包。缺对象时保留阻断。以下命令仅使用已审核本地代码及 CPU 夹具。

```sh
(
  set -eu
  sandbox=$(mktemp -d)
  git archive HEAD agent_framework tests | tar -xf - -C "$sandbox"
  git archive 7ab42b7675b8411aea51d5c0ac24e3fb62767aaa agent_framework/bench/timing.py agent_framework/bench/gate0.py | tar -xf - -C "$sandbox"
  git archive 025952379273e6c8fcadb5db0eec0a250cb3144f agent_framework/numerics tests/numerics_examples.py | tar -xf - -C "$sandbox"
  cd "$sandbox"
  for kind in training inference; do
    pin=$(python3.11 -B -S -m tests.external_case "$sandbox/$kind" "$kind")
    cat "$sandbox/$kind/ws/FINAL.json"
    echo
    python3.11 -B -S -m agent_framework.harness.external --private "$sandbox/$kind" --assignment-sha256 "$pin"
    python3.11 -B -S -m agent_framework.harness.external --private "$sandbox/$kind" --assignment-sha256 "$pin" --result submit-0
  done
  pin=$(python3.11 -B -S -m tests.external_case "$sandbox/quick" training --quick)
  rc=0
  python3.11 -B -S -m agent_framework.harness.external --private "$sandbox/quick" --assignment-sha256 "$pin" || rc=$?
  test "$rc" -eq 2
)
```

正例预期 `offline_verified`，快速检查包装例预期 `INVALID / not_final`。所有响应的 `production` 均为 `blocked`。合成数据由测试侧生成，本例实时打印的指派摘要只适用于本地复跑。

## 正式接线缺口

#19 的测试可使用真实 Service 与测量、构建、观察者替身核对字段。生产 CLI 没有该适配，未增加第二套注册表。#16 回放不采集实际计时，#15 单步比较不签发分级。仍需可信作业方生成最新证据快照和实际加载记录、#14 只读挂载和租约、#6 认证与独立签批、任务特有的多种子或非劣门、实机三进程与完整使用路径。真实设备、GPU、站点隔离、实际存盘恢复、服务缓存、模型和双驱动均未在此验收。
