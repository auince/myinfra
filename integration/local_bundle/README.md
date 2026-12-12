# 从固定提交复跑本地组合

只供受信任的本地操作者使用。输入是本仓库中已批准、已存在的完整 Git 提交。入口只组合文件和运行本地回归，不向模型开放，不注册工具，不签发正式验收结论。临时目录隔离文件和状态，无法隔离恶意代码。只对已审查可离线运行的版本使用 `--check`。

## 从项目根运行

从交付记录取入口提交的 40 位小写 SHA，赋给 `ENTRY`。这一外部锁避免在提交里引用自身。当前目录已有该版本入口时运行一条命令即可。

```sh
TMPDIR=/tmp python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --check
```

验收工作区只有 Git 对象时，在其项目根执行以下命令，无需切换分支或读取其他工作区。入口校对自身文件与指定提交的字节，从该提交读取 [versions.json](versions.json)。不使用当前分支、用户暂存内容或本地修改选版本。

```sh
(
  set -eu
  test "${#ENTRY}" -eq 40
  case "$ENTRY" in *[!0-9a-f]*) exit 2 ;; esac
  tmp=$(mktemp -d /tmp/myinfra-entry.XXXXXXXX)
  GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL='' GIT_NO_REPLACE_OBJECTS=1 \
    git cat-file blob "${ENTRY}:integration/local_bundle/bundle.py" > "$tmp/bundle.py"
  TMPDIR="$tmp" python3.11 -I -S -B "$tmp/bundle.py" --entry "$ENTRY" --check
)
```

使用已装的 Python 3.11、Git 和系统编译器。入口不下载或安装依赖。标准输出只给组合根 `src/` 的绝对路径。先检查退出码，回归失败也会保留路径和日志。去掉 `--check` 可仅导出。每次都新建私有目录，拒绝输出到来源仓库内。调用方保留需要的证据后可自行清理本次临时目录。

| 组合根的同级文件或目录 | 用途 |
| --- | --- |
| `manifest.json` | `versions` 锁定入口、基点、模块和缺项。`files` 逐路径列出归属、Git 模式、blob 和 SHA-256。`inventory_sha256` 对排序后的文件清单取摘要。`local_snapshot` 记录独立快照提交及 tree |
| `state/` | 本次回归专用的 HOME 和 TMPDIR，子进程使用最小环境，不继承用户凭证或外部 Python 搜索路径 |
| `unittest.log`、`a0.log` | `--check` 分别执行 Python 3.11 的 `-B -m unittest discover -s tests -v` 和 `agent_framework.site.verify(PACKAGE)`。任一失败、快照提交变化或工作树变脏均返回非零。另查日志中的跳过项，退出 0 不能证明所有依赖都已实测 |

在入口所在项目根可单独验证导出器，再对比两次导出的完整清单。自检只用临时 Git 数据，不依赖试点提交已在 CI 内。

```sh
(
  set -eu
  python3.11 -B -m unittest discover -s tests -p test_local_bundle.py -v
  a=$(python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY")
  b=$(python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY")
  test "$a" != "$b"
  cmp "$a/../manifest.json" "$b/../manifest.json"
)
```


## 范围与证据

仅导出清单内已批准的版本。模块值为 `null` 且列在 `pending` 中的部分没有纳入本次回归。不同来源分别核对固定起点与提交的完整树差异，拒绝改写、删除、路径争用、越界与链接。新建临时 Git 仓库后逐项核对模式和 blob，生成无父提交的本地快照。来源以清单为准。入口和自检留在控制端。

模块范围覆盖双试点、共享计时、源码版本、源码运行环境、共享工具、API 入口与两项适配。文件范围不代表实际交付。两个适配参数仅核对期望提交，不能替换已锁定的提交。仅在两个试点均已锁定时，为运行环境测试在临时对象库保留两个试点提交及其树，不带父历史。

数值模块来自独立开发线，`numerics_base` 必须等于它与登记提交的唯一共同祖先。其变更只允许新增数值包、样例及三份专测。用组合根的 `PYTHONPATH="$PWD" python3.11 -B -S -P -m unittest discover -s tests -p 'test_numerics*.py' -v` 核对 CPU 合成用例。九组命令见数值包说明，退出 3 时按 JSON 区分缺证、未定与错误，均不能算通过。

普通用户运行时，核验期间暂时移除临时源码目录的写权限，防止子进程缓存污染源码。退出时恢复权限，保留对忽略文件的检查。隔离目录和单测不能替代实机验证或独立终审。
