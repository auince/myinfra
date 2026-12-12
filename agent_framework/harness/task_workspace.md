# #14 作业工作区与离线预览

这组入口供可信控制器创建新工作区、准备 HOME 和检查隔离配置。API 和原生 Codex 共用同一条路径。脚本只初始化本地目录或输出预览，不能启动评测、授予资源或写入验收结果。A0 入口及冻结清单独立。

## 从仓库根目录复跑

使用 Python 3.11。下面的例子只向新建临时目录写入，保留目录供检查。每次复跑从第一行开始。

```sh
work="$(python3.11 -B -S -c 'import tempfile; print(tempfile.mkdtemp())')"
scripts/init_task.sh demo --work-root "$work" --run-id r1 --attempt-id a1 \
  --max-jobs 2 --no-clone > "$work/receipt.json"
root="$(python3.11 -B -S -c 'import json,sys; print(json.load(sys.stdin)["task_root"])' < "$work/receipt.json")"
job="$(python3.11 -B -S -c 'import json,sys; print(json.load(sys.stdin)["job_id"])' < "$work/receipt.json")"
scripts/setup_home.sh "$root" codex --job-id "$job"
scripts/sandbox.sh "$root" --job-id "$job" --dry-run --gpus 0,1 -- simulate
```

正例返回 0。预览含 `dry_run=true`、`executable=false`、`lease=null`、`requested_indices=[0,1]`。预览中的 `argv` 在 `--` 结束，省略命令和参数。不会查询设备或根据索引猜测 minor。请勿把秘密作为命令行参数传给任何入口。

下列每条命令预期返回 2。前三条分别请求真实启动、越权共享和缺少分隔符的预览，最后一条尝试改用原有 HOME。

```sh
scripts/sandbox.sh "$root" --job-id "$job" -- simulate
scripts/sandbox.sh "$root" --job-id "$job" --dry-run --ipc shared -- simulate
scripts/sandbox.sh --dry-run "$root" --job-id "$job" simulate
scripts/setup_home.sh "$root" api --job-id "$job"
```

```sh
python3.11 -B -S -m unittest discover -s tests -p 'test_task*.py' -v
python3.11 -B -S -m unittest discover -s tests -v
python3.11 -B -S -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

## 控制器接线

1. `workspace.init_task(work_root, task_name, run_id=..., attempt_id=...)` 使用已存在、当前用户所有、权限为 0700 的专属工作根。可另给不重叠的私有 `local_tmp_root`。每次尝试在 `jobs/<run>/<attempt>/<task>` 独占创建目录，制定区为同级 `<task>_formulation`。已有目录、错版和中断残留都不复用。保留失败现场，检查上次操作后换新 attempt。并发争用同一路径时只有一个创建者成功。
2. 保存返回的 `task_root` 和 `job_id`。后者绑定工作根、任务、运行、尝试、所有者、目录身份、站点配置摘要、目标提交和构建策略。它用于核对一致性，不能作为权限令牌。控制器须独立认证请求者，并从自己的记录取得这两个值。CLI 仅建空源码目录。既有 Python 初始化钩子选择克隆时仅使用本地固定配置，核对新检出的 HEAD、分支和洁净状态。仅纯 Python 工作树链接基线扩展，`native=True` 跳过软链。实际版本、构建和加载证据归上游执行器复验。
3. `workspace.setup_home(task_root, engine, job_id=...)` 只允许准备一次。没有可信技能来源时保留空目录。站点控制器可提供 `skill_provider(scope)`，返回 `{"scope": scope, "files": {"index.json": bytes, ...}}`。scope 包含 task_id、run_id、attempt_id、site_ref、owner_uid、engine、job_id。上游负责按负载和阶段授权、筛选、核对摘要并生成索引。这里按原字节投递到 `skills/`，Codex 另有同内容的 `.codex/skills/`。不接受原始卡目录、名称名单或客户端传入的回调。切换权限或任务必须新建尝试。
4. `task_sandbox.build_task_sandbox_command(task_root, None, (), command, job_id=..., dry_run=True)` 生成配置预览。只允许私有 IPC、独立 PID、禁网和空设备列表。整个作业拟共用一个新的 IPC 域和私有 tmpfs，禁止绑定宿主共享内存。命令行的 `--dry-run` 可在根路径前后，但必须位于 `--` 前。PREP、host 网络、自填设备与权限、任意环境和配置覆盖均不开放。旧的直接执行及在线诊断入口已关闭。

工作区默认只读。候选源码、WORK_LOG、FINAL、runs 可写，runs/final 由外部终审写入。输入、参考、基线、bench、numerics、task、harness 和 sandbox.env 均只读。制定区、日志、控制器回执和宿主 HOME 不挂入。每个作业独占 HOME、tmp、通信目录、build 和缓存。MAX_JOBS 受本地配置上限约束。环境文件与预览都由 `Job.environment` 生成，使用沙箱内路径，禁止在宿主执行该文件。初始 FINAL 只是占位。

## 外部依赖和未验证项

- `task_policy.project_b0_site(local, metadata, validate_site_profile=...)` 仅返回独立的 B0 文档副本。可信站点必须另给 runner、protected_resources、capabilities、inventory_ref、lease_policy_ref，以及 B0 自带的校验器。保留设备顺序、UUID 与保护位。B0 文档不能反向作执行配置。缺少可信核验或同一修订已有不同内容时停止登记，交由站点负责人处理。投影、空闲盘点和本地文件锁都不构成站点租约。
- `read_strict_env_file` 仅供可信侧验证。要求私有来源目录及其下唯一的常规 `.env`，当前用户所有、0600、无软链或硬链，控制器的 `check_ignored` 还须确认文件未跟踪且被 Git 忽略。只返回该引擎允许的键名。没有凭证注入，脚本以空环境加固定 PATH 启动模块。
- `resolve_gpu_devices` 和 `check_site_health` 只消费注入的诊断读数。没有受保护服务身份证明时健康状态不放行。`expired_sample` 只模拟可信记录、目录身份、所有者、到期时间和互斥锁的核验，生产入口没有删除操作。
- Linux 挂载与访问权限、受保护服务与正式租约、真实设备可见性、作业内 CUDA IPC、离线与获批联网、实际扩展导入和编译缓存、独立裁判冻结及双驱动会话仍需另行验收。
