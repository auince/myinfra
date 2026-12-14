# 从任务提交安装框架与核验进程

`create_backend(context)` 只接收服务端注入的上下文。API Agent 和 Codex 共用同一实例的 `call(tool_name, arguments)`。工具清单、身份绑定和跨模块请求去重由 MCP 服务负责。此模块只处理 `env_build` 和 `env_verify`。未配置策略、缺少依赖或证据时返回 `unavailable`，其余工具也默认不可用。客户端不能指定路径、命令、策略、证明或作业身份。

**本地执行边界**　`TrustedLocal` 仅供事先人工审核的本地源码、构建脚本、依赖、工具链和演练函数。默认无策略。只允许列出的完整多仓提交组合，不能把模型提交或解析器返回的提交自动加入白名单。venv、临时 HOME、清空继承环境、禁用 pip 索引和隐藏 CUDA 设备提供环境隔离，无法限制同一用户的文件、网络、系统调用或恶意代码。生产执行还需要受信站点在构建和运行时提供独立身份、只读输入、私有写区、断网、资源和进程树控制、外部观测、作业租约与独立裁判。当前未接这些能力，禁止运行未审核的改动，禁止以本地演练结果启动正式测量。

## 复跑

在仓库根目录用带 `venv` 和 `ensurepip/_bundled/pip-*.whl` 的 CPython 3.11 运行。无需网络、外部依赖、模型或显卡。C 扩展用系统 `cc` 和当前解释器的 `Python.h`，缺少时对应测试会显示跳过。macOS 使用 dyld，Linux 需要可读的 `/proc/self/maps`。

```sh
python3.11 -B -m unittest discover -s tests -p 'test_source_runtime_git.py' -v
python3.11 -B -m unittest discover -s tests -p 'test_source_runtime_submodules.py' -v
python3.11 -B -m unittest discover -s tests -p 'test_source_runtime*.py' -v
python3.11 -B -m unittest discover -s tests -v
python3.11 -B -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

[演练数据与最小构建入口](../../tests/test_source_runtime.py)在临时目录生成 Git 仓库、零外部依赖的 PEP 517 后端和 C 扩展。每次提交用新 venv 和新进程安装并执行。五次输出应为 `[1,2] → [7,2] → [7,9] → [7,2] → [1,2]`。第三次取证成功后测试刻意覆盖旧扩展，要求拒绝继续取证和再次启动。其余负例包括无审批、缺提交、脏目录、跨尝试复用、伪造证明、可变导入路径、构建失败和只握手未执行。

[格式测试](../../tests/test_source_runtime_adapters.py)自行生成名为 torch、vllm、trl 的微型替身，分别执行推理、训练和生成角色的本地函数。若同一工作树包含两个试点的校验器，还会调用 `bind_source` 和 `bind_processes`，仅在内存模拟站点字段。缺少校验器时仅跳过该项兼容校验。

## 服务端组合

以下 Python 片段使用调用者事先审核的微型包提交。对应的完整示例见测试里的 `context`、`build_verify` 和 `process`。扩展项目以一个仓库、一个同名 Python 包与发行版为单位，注册额外的必需子模块、原生扩展和上游依赖。按字典顺序安装。

```python
from agent_framework.source_runtime import Project, TrustedLocal, create_backend
from agent_framework.schemas import canonical_digest

policy = TrustedLocal(
    projects={"tiny": Project("tiny", "1.0", native=("tiny._C",))},
    reviewed=({"tiny": reviewed_full_commit},),
    entrypoints={"inference": "tiny:exercise"},
)
backend = create_backend({
    "task_id": task_id, "run_id": run_id, "attempt_id": attempt_id,
    "state_dir": absolute_attempt_directory, "resolve_revision": resolve_revision,
    "runtime": {"policy": policy},
})
built = backend.call("env_build", {"request_id": "build-1", "revision_id": revision_id})
assert built["ok"]
checked = backend.call("env_verify", {"request_id": "verify-1", **built["data"]})
assert checked["ok"] and checked["data"]["verified"]
with backend.process(revision_id, built["data"]["build_id"], checked["data"]["proof_id"],
                     "inference:0", canonical_digest(workload), target="exercise") as job:
    output = job.run()
    observation = job.evidence()
```

- `resolve_revision(revision_id)` 返回 `{"revision_id": ..., "repos": [{"repo_id": ..., "commit": ..., "tree": ..., "path": ...}]}`。需要绝对路径的稳定只读检出，保留执行位和受限的树内符号链接。Git 提交对象和文件树都复算。无 `.git` 的纯文件导出另需受信策略的 `exported_trees={完整提交: 完整树标识}`。带子模块的树必须预先离线检出全部嵌套提交，缺少 gitlink 对象或文件即失败。
- 私有 `state_dir/runtime/` 存放构建、锁和带 HMAC 的索引。索引使用本次尝试生成的本地密钥，防止误写和只改回执文件。密钥与索引都在同一信任域，不能对抗同 UID 攻击者。客户端仅见 ID 和固定错误。相同请求返回原结果，成功记录重放前复检，冲突返回 `conflict`。失败后换请求 ID 再试。
- 每次新构建先复制核对过的源码，再从第二份可写副本构建，保留第一份和本次 wheel。安装后的包文件逐一比对 wheel。版本、上游构建、Git 树、源码 SHA-256、准备后的输入、依赖 wheel、编译器、解释器、ABI、运行模块代码和整个安装目录被绑定。自检与清单复核成功才原子发布索引。失败目录不发布，旧环境不改动。中断后无索引的目录不能使用。
- `env_verify` 新请求启动独立导入自检，返回 `verified` 和 `proof_id`。仅允许服务端通过 `inspect(revision_id, build_id)` 读取内部清单。自检凭证不包含作业执行结论。
- `process` 只运行策略中固定的无参函数，返回非空的 JSON 结果。由实际执行该函数的子进程在调用前后报告解释器、模块路径、加载器、文件 SHA-256、安装来源、映射的框架原生库和适用的 PyTorch ABI。父进程用独占 socket、随机挑战、Popen PID、实例随机数、任务三元组、版本、构建、角色、目标和负载摘要核对。重复调用前后与取证时都重新检查，关闭或校验失败后句柄失效。遇到不能关联本地 wheel 的动态模块、JIT 库或导入别名时保守拒绝。该通道不能证明不受信任的进程自行上报的内容，也不能证明某个 GPU 内核确实执行。
- `adapters.deployment_fields(manifest)` 给出 #4 冻结前的部署字段。以 `canonical_digest(frozen["workload"])` 绑定服务，`inference_projection(backend, job, revision_id, build_id, frozen, target)` 返回本地 `source_proof` 格式，不签发站点授权。#5 用 `source_lock(manifest, {"trainer:0": ["trl","torch"], "rollout:0": ["trl","torch","vllm"]})` 预登记各进程。每个 rank 独立启动并以 `canonical_digest(plan)` 绑定，`grpo_projection(backend, jobs_by_slot, revision_id, build_id, plan)` 核对全部槽位和活进程后返回本地 `receipts`。两种封装均标记 `kind=local_exercise`，只用于格式对接。禁止将投影或自检写成正式站点证据。真实服务另需站点核实服务所有者、全部工作进程、存活区间、独占和运行隔离条件。

## Git 兼容与隔离

普通 SHA-1 夹具直接执行 `git init`，不指定对象格式。运行端读取本地检出时，核对 `rev-parse --show-toplevel` 的完整输出与已解析的绝对根路径，拒绝额外行、选项回显或其他目录。随后用 `hash-object --stdin` 对空输入实测对象格式，核对完整对象 ID，再用原始 commit 字节和逐层展开的文件内容复算提交与树。版本号和命令退出状态都不足以确认能力。

只有 64 位十六进制对象 ID 才需要 SHA-256 能力。无 `.git` 的 SHA-256 导出在本次尝试的临时目录初始化空的 SHA-256 裸仓库，用同样的空对象测试核实结果。初始化不支持、格式不符或输出异常时返回 `unavailable`，禁止回落到 SHA-1。运行端 Git 子进程禁用传输和交互，隔离系统、用户与继承的 Git 配置。测试夹具只允许本地文件协议。

[Git 专项测试](../../tests/test_source_runtime_git.py)区分本机实测和模拟响应。若当前 Git 明确拒绝 SHA-256 初始化，则跳过真实 SHA-256 正例，仍执行不支持、格式降级及未知选项回显等拒绝用例。

## 只读 Git 子模块

构建端直接消费 `resolve_revision(revision_id)` 返回的私有子模块表。下例省略了完整对象哈希，实际值必须是与顶仓格式一致的 40 或 64 位小写十六进制串。

```python
{"revision_id": revision_id, "repos": [{
    "repo_id": "tiny", "path": checkout, "commit": top_commit, "tree": top_tree,
    "submodules": [
        {"path": "vendor/calc", "commit": calc_commit, "tree": calc_tree},
        {"path": "vendor/calc/vendor/calc", "commit": leaf_commit, "tree": leaf_tree},
    ],
}]}
```

普通仓库可以省略 `submodules` 或传空列表。路径为相对顶仓的规范 POSIX 路径，嵌套模块扁平列出。解析器必须从其受控 Git 对象库确认每个目标提交及对应根树。没有 `.git` 的展开目录本身无法证明提交与树的关系。策略仍要审核顶仓提交并设置 `exported_trees`，若另有子模块的树锁则必须一致。构建端不会从客户端、`.gitmodules`、子目录的 HEAD 或未经核验的清单推断绑定。对外工具只应返回合同规定的公开字段，必须剔除内部检出路径和子模块表。

构建端从叶子向上复算每层展开内容。子树匹配后，父树以 `160000` 和子模块提交计算对应项。普通目录仍按 `040000` 和子树计算。顶仓树和所有绑定均须核验，文件、执行位、符号链接和路径均参与校验。符号链接不能离开所属子模块。构建前复查实际暂存副本，框架准备脚本和 wheel 构建完成后再次检查子模块。子模块改动、额外文件、失配或缺失均阻止安装或复用。需要生成文件时使用独立构建目录。

[专项测试](../../tests/test_source_runtime_submodules.py)用本地 Git 初始化单层和嵌套同名子模块。直接导入同一工作树的 `agent_framework.source_revisions`，不查询项目历史或补拉对象。实测普通包与单层子模块共同构建。在嵌套场景调用修改和回退，分别安装并启动三个新进程，预期输出 `[1,7,13] → [5,7,13] → [1,7,13]`。移走临时版本库的子模块提交对象后，即使展开文件完整，新建和复用都应失败。单模块缺少版本端时跳过两项联调，其余校验用可信解析器夹具。

组合验收在两端代码所在的仓库根目录运行以下命令。缺少版本端、未收集到两项测试、跳过或失败均返回非零退出码。

```sh
python3.11 -B -c '
import sys, unittest
loader = unittest.TestLoader()
loader.testNamePatterns = ["*test_pinned_resolver_*"]
suite = loader.discover("tests", pattern="test_source_runtime_submodules.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.testsRun != 2 or result.skipped:
    sys.exit("Both source_revisions integration tests must run and pass")
'
```

## 三类源码构建

版本来自[项目环境](../../docs/00_PROJECT_CHARTER_AND_ENV.md)和[冻结站点配置](../sites/l40-frp.json)。`PILOT` 规定依赖顺序，`PILOT_COMMITS` 只含仓库已有的两个完整基点。下表给出在受信隔离构建区的流程，未在实机运行。

| 顺序 | 版本与输入 | 必需步骤和加载检查 |
| --- | --- | --- |
| 1. PyTorch | `2.13.0+cu129`。站点未给出源码提交，须独立审核完整 SHA 和递归子模块 | 在离线副本编译 ATen、libtorch 和 `torch._C`，用新环境作 CMake 前缀。核验实际 CUDA 12.9、C++ ABI 和映射库。参见 [PyTorch 源码安装](https://github.com/pytorch/pytorch#from-source)和[版本生成逻辑](https://github.com/pytorch/pytorch/blob/v2.13.0/tools/generate_torch_version.py)。 |
| 2. vLLM | `0.32.0`，`5df63a7203cdb9328d824a27b682e77c7b9928be` | 先安装上一步的 torch。只在可写副本执行 `tools/use_existing_torch.py`，编译本次 C++/CUDA 扩展，核验 `vllm._C_stable_libtorch` 和 `vllm._custom_ops`。参见 [v0.32.0 上游步骤](https://docs.vllm.ai/en/v0.32.0/getting_started/installation/gpu/)、[构建依赖](https://github.com/vllm-project/vllm/blob/v0.32.0/requirements/build/cuda.txt)与[版本处理](https://github.com/vllm-project/vllm/blob/v0.32.0/setup.py)。 |
| 3. TRL | `1.21.0.dev0`，`3dc70fbaaf80c3fcf3fa1b2860f30f659dca0e81` | 从固定副本构建 Python wheel，核验 `trl.trainer.grpo_trainer`，异步等额外模块由策略补充。生成进程还需核对其 vLLM 和 torch。参见 [TRL 源码安装](https://huggingface.co/docs/trl/installation)和[固定版本](https://github.com/huggingface/trl/tree/3dc70fbaaf80c3fcf3fa1b2860f30f659dca0e81)。 |

先准备 Python 3.11、GCC/G++ 12.4、C++20、CMake、Ninja、CUDA Toolkit 12.9.1 和 sm_89。策略的 `tool_path` 应指向锁定的编译器与 nvcc，`cuda_home` 指向同一工具链。用 `Wheel(absolute_path, sha256)` 逐个锁定非框架的构建和运行依赖。完整清单须由站点提供。`policy.PILOT_CONSTRAINTS` 只列关键版本，包含 `torchcodec==0.16.0+cu129` 和 `nvidia-cutlass-dsl==4.8.0`。[上游 CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.32.0/requirements/cuda.txt)含 cu13 extras，禁止直接在线解析。缺少经审核的兼容依赖、离线 CUTLASS、CMake 或 Rust 源等输入时停止，不能临时下载或换用二进制框架。当前没有打包或验证这些实机依赖。

以下命令展示执行器中关键步骤的等价顺序，供站点审核。在每个独立构建中，`PY` 是全新私有 venv 的解释器，`PIP` 是受信解释器附带的 pip wheel 内部 `pip` 目录。每个 `*_WHEEL` 指刚生成且已核对名称、版本与摘要的唯一文件，`*_SRC` 指可写构建副本。这些命令只说明顺序，执行入口始终由服务端策略控制。

```sh
export CMAKE_PREFIX_PATH="$VENV" TORCH_CUDA_ARCH_LIST=8.9 USE_CUDA=1 MAX_JOBS=2
export PIP_CONFIG_FILE=/dev/null CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
"$PY" -I -B "$PIP" install --no-index --no-deps --no-compile "$LOCKED_DEPS"/*.whl
PYTORCH_BUILD_VERSION=2.13.0+cu129 PYTORCH_BUILD_NUMBER=1 \
  "$PY" -I -B "$PIP" wheel --no-index --no-deps --no-build-isolation -w "$OUT/torch" "$TORCH_SRC"
"$PY" -I -B "$PIP" install --no-index --no-deps --no-compile "$TORCH_WHEEL"
(cd "$VLLM_SRC" && "$PY" -I -B tools/use_existing_torch.py)
VLLM_VERSION_OVERRIDE=0.32.0 \
  "$PY" -I -B "$PIP" wheel --no-index --no-deps --no-build-isolation -w "$OUT/vllm" "$VLLM_SRC"
"$PY" -I -B "$PIP" install --no-index --no-deps --no-compile "$VLLM_WHEEL"
"$PY" -I -B "$PIP" wheel --no-index --no-deps --no-build-isolation -w "$OUT/trl" "$TRL_SRC"
"$PY" -I -B "$PIP" install --no-index --no-deps --no-compile "$TRL_WHEEL"
"$PY" -I -B "$PIP" check
```

实际执行器清空继承环境，禁用 pip 缓存和自动依赖安装。版本变量只为去掉 `.git` 的构建副本提供包标签，来源靠独立 Git 树和构建证据核实。全程禁止 editable、`PYTHONPATH` 注入、借用旧扩展和 `VLLM_USE_PRECOMPILED`。

## 变更、故障与恢复

1. 由源码模块提交或 `source_rollback` 生成新的跨仓版本。旧提交与失败记录保留。重新审核组合并使用新请求 ID。
2. 任何 Python、C++、CUDA、子模块、依赖、解释器、ABI、工具链或运行模块版本变化均从干净目录按顺序重建全部项目。没有跨版本的编译缓存复用。若固定 rollout 的构建摘要改变，停止原对照，重新冻结组合实验。
3. 关闭旧服务、训练 rank 与生成进程，重新 `env_build`、`env_verify` 并为每个槽位启动新进程。恢复同一历史构建也须重新核验全部输入和文件。不能用历史进程回执、修改目录链接或正在运行的解释器代替重启。
4. 失败时保留上个已发布环境，先检查解析器的提交、树、白名单、依赖和编译器。历史源码被撤销授权、缺失或环境被污染时停止使用，恢复受信输入后另建环境。正式跑分仍需独立站点和裁判验收。
