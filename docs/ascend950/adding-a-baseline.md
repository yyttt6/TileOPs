# 给 Ascend 950 算子添加性能 baseline

算子作者可以自己提交 baseline。需要两份关联的 PR：在 [TileOPs](https://github.com/yyttt6/TileOPs/tree/ascend950-v0.1.0) 提交公开算子和 manifest，在 [tileops-ascend-baselines](https://github.com/yyttt6/tileops-ascend-baselines) 提交对照实现、可复现的测量入口和证据。两个 PR 互相链接，并注明实际测量的算子提交 SHA。在 baseline PR 处于草稿时就可以请维护者复核一个用例。

### 1. 确定要补哪些用例

在算子 PR 的受测提交上操作；新算子尚未合并时，主分支不会列出它的 case。下例用 `QSAFwdOp`，处理独立 K/V 的 DSA 时换成 `DSASeparateKVFwdOp`。先绑定已安装依赖的项目环境：

```bash
CORE=$(pwd)                       # TileOPs 仓库根目录
BASE=/path/to/tileops-ascend-baselines
export PYTHONPATH="$CORE/src:$CORE:$CORE/scripts/ci:$CORE/scripts/ci/nightly_support"
OP=QSAFwdOp
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python - "$OP" <<'PY'
import json, sys
from benchmarks.api import cases
for c in cases(sys.argv[1]):
    print(c.id, json.dumps(c.params, sort_keys=True))
PY
```

对照[网页的当前结果 JSON](https://yyttt6.github.io/TileOPs.github.io/benchmarks/current-results.json)和 [CI 工作流固定的快照版本与 SHA256](../../.github/workflows/ascend950.yml)。匹配需要算子名、case ID、完整的 shape、dtype、标量、布局、可选输入和输出语义。单位、精度、掩码语义或融合边界不同的记录应单独标注。新增公开名称还需维护者确认纳入项目清单；补齐 baseline 和变更公开清单是两项独立验收。

### 2. 接好对照实现

在 baseline 仓库为这批用例建立单独目录。可复制已合入示例中的 [逐 case 测量器](https://github.com/yyttt6/tileops-ascend-baselines/blob/0eede2e3/catalog/upstream12-20261125/measure_release_case.py) 作为起点。示例默认计时 `case.torch`；使用厂商库时，将 `run()` 中的 `Implementation(run=case.torch)` 换成你绑定的公开设备实现，并把记录的 `provider` 改为真实库名。对会修改输入的实现，按其合同使用 [private_inputs](../../benchmarks/baselines.py) 和 reset。适配器要接收本 case 的真实输入，返回与公开算子相同的全部输出。

- **QSA（#155）**：CPU FP32 oracle 可以校验数值。计时对手应在设备上完成 QK、mask/softmax、PV 和输出。若使用 GenericBlockSparseAttention，在被计时调用内包含逻辑索引到厂商输入的转换、必要的 padding、元数据准备和裁剪；空选择行应返回零。
- **独立 K/V DSA（#152）**：使用独立 K、V、公共索引和布尔 keep mask。对照与候选使用相同的掩码、缩放、输出布局及 dtype。说明 BNSD 等布局转换、GBSA metadata 和主算子各在何处执行。长序列也要验证完整输出；可以分块计算参考答案。
- 记录对照库的 commit、构建参数和加载的二进制哈希，说明实际调用入口。每项计时要覆盖完整调用内的设备工作。Golden 是正确性证据；正式 baseline 要真实执行对照实现。

### 3. 在二号机测量并回放

正式验收使用项目认可的物理 32 Cube / 64 Vector Ascend 950 环境。先运行一个 case；通过后逐项覆盖 manifest。示例中 `DRIVER` 指向你上一步保存的测量器，`CASE_ID` 从第 1 步输出复制。请用实际的 case ID 和 Python 环境替换示例值。

```bash
DRIVER="$BASE/catalog/my-operator/measure_release_case.py"
CASE_ID=decode-24k
RUN=$(mktemp -d)
npu-guard run --owner "baseline/$OP/$CASE_ID" --wait 3600 --timeout 3600 \
  --receipt "$RUN/guard.json" -- \
  python "$DRIVER" "$OP" "$RUN/evidence" --case-id "$CASE_ID"
```

每次用新的输出目录。原始 profiler 路径要保留到复核结束。生产测量器做 3 次 warmup、15 个窗口，每次按协议 flush 1 GiB，校验最后一次计时输出及输入保留性。以下是单 case 的 CPU 回放，可在同一台机器、原始路径仍可读时运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python - "$RUN" "$OP" "$CASE_ID" <<'PY'
import json, sys
from pathlib import Path
from complete_profile import replay_coverage
root, op, cid = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
g = json.loads((root / "guard.json").read_bytes())
assert g["phase"] == "finished" and g["exit_code"] == g["workload_exit_code"] == 0
assert g["performance_valid"] and g["workload_completed"]
assert not g["conflict_detected"] and not g["visibility_lost"]
rows = [json.loads(s) for s in (root / "evidence" / (op + ".jsonl")).read_text().splitlines()]
assert len(rows) == 1
r = rows[0]
assert (r["op"], r["case_id"], r["status"]) == (op, cid, "passed")
c, m = r["correctness"], r["measurement"]
assert c["checked_outputs"] == c["total_outputs"] > 0 and not c.get("unchecked_reason")
assert (r["warmup"], r["repeats"], r["flush_bytes"]) == (3, 15, 1 << 30)
assert len(m["latency_samples_ms"]) == len(replay_coverage(dict(m, repeats=15))) == 15
print(cid, r["provider"], m["latency_ms"] * 1000, "us")
PY
```

### 4. 在 PR 中交付和验收

按 [已合入的 baseline PR #2](https://github.com/yyttt6/tileops-ascend-baselines/pull/2) 和 [正式记录样例](https://github.com/yyttt6/tileops-ascend-baselines/blob/0eede2e3/catalog/upstream12-20261125/isolated-release.json) 的结构提交：逐 case 的合同和 seed、库与源码版本、硬件与工具链、完整输出校验、guard 回执、15 个原始窗口的可访问位置与 SHA256、每次设备耗时和算术平均值。注明计时单位，列出缺测或失败项。私有机器上的绝对路径需要配上维护者能取得的原始证据归档。请勿提交凭据或依赖环境本体。

维护者回放证据，按合同核对 [CI 匹配器](../../scripts/ci/pr_performance.py)，将已验收的行加入网站的 [snapshot 和 release 索引](https://github.com/yyttt6/TileOPs.github.io/tree/main/data/baseline-cache)，再更新 CI 固定的快照提交和 SHA256。最后核对 CI 的 `comparisons.json` 与网页对应行的测量 ID、库名和延时。每个 case 用**最快合格 baseline 的设备时间 ÷ TileOPs 设备时间**，项目性能门槛为 ≥0.8×。如果没有二号机权限，仍可先提交适配器、锁定版本和用例清单，让维护者在规范环境复跑。
