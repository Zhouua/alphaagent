# AlphaAgent × AlphaMining 对齐实验

本实验使用单一协议 `alphamining-aligned-csi300-o2o10-v1`。AlphaAgent 只负责在
train/validation 上挖掘并冻结因子表达式；最终 test 由独立公共评估入口读取。所有大文件位于
`artifacts/experiments/alphamining_aligned/`，不进入 Git。

## 固定协议

| 项目 | 设置 |
|---|---|
| 数据 | Qlib `cn_data`；`open/high/low/close/volume/vwap` |
| 股票池 / 基准 | PIT `csi300` / `SH000300` |
| Train | 2010-01-01 ～ 2019-11-30 |
| Validation | 2020-01-01 ～ 2021-11-30 |
| Test | 2022-01-01 ～ 2025-12-31 |
| Target | `Ref($open, -11) / Ref($open, -1) - 1` |
| Ruler | Qlib `LinearModel(ridge, alpha=10, fit_intercept=False)` |
| Portfolio | Qlib `TopkDropoutStrategy(topk=50, n_drop=5)`；OPEN 成交 |
| Costs | 买 5 bps、卖 15 bps、最低 5 元；初始资金 1 亿元 |

2019-12 和 2021-12 是 10 日前瞻标签的 embargo。pooled Gate 2 只拼接 train 与 valid
逐日 RankIC，不把 2019-12 当训练样本。TopkDropout 的 `n_drop=5` 是“每日最多换 5 只”；
实际换手可能更低，持有期也不是机械固定 10 日。10 日只定义监督标签。
“换手 ≤ 10%”是 5/50 的单边持仓替换口径；Qlib 报告的 `turnover` 是买入+卖出的双边成交额/AUM，
因此它的数值自然上限接近 20%，不代表 `n_drop=5` 协议漂移。

## 服务器安装（无 Docker / 无 Conda）

不要安装 Docker，也不要运行 Docker-in-Docker。仓库已用 `.python-version` 固定 pyenv 3.11.8：

```bash
pyenv local 3.11.8
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/pip install -e '.[dev,mining,qlib]'
.venv/bin/python -c "import qlib; print(qlib.__version__, qlib.__file__)"
```

最后一条应显示 `pyqlib` 的 `qlib` 模块，版本 0.9.7，且路径位于当前 `.venv`。如果服务器已经
准备好 cn_data，只需指定：

```bash
export QLIB_PROVIDER_URI=/absolute/path/to/.qlib/qlib_data/cn_data
```

建议先确认存在：

```bash
test -f "$QLIB_PROVIDER_URI/calendars/day.txt"
test -f "$QLIB_PROVIDER_URI/instruments/csi300.txt"
```

## 1. 生成搜索 panel

```bash
.venv/bin/python scripts/prepare_aligned_panel.py
```

该命令只请求 2009 warm-up、train、validation，输出最大日期必须是 2021-11-30，终端必须显示
`test rows=0`。warm-up 只让 2010 年首日的滚动因子拥有过去数据，不参与指标。

## 2. 校验并挖掘

```bash
.venv/bin/python scripts/run_aligned_mining.py --check-only
.venv/bin/python scripts/run_aligned_mining.py
```

`.env` 仍需提供 `OPENAI_API_KEY`、`MODEL`，可选 `OPENAI_API_BASE`。96 GiB 内存下默认允许 4 个
并行 eval；若服务端 CPU 较少，可在协议 YAML 的 `mining.max_parallel_eval` 与
`max_tool_workers` 同时降到 2。

对齐模式只允许六个公共字段和可导出的 Qlib 时序算子。提交时先执行 AlphaMining 等价 Gate：
为避免“同名算子但数值语义不同”，对齐子集刻意排除 AlphaAgent 与 Qlib 实现不完全相同的
`EMA/WMA/TS_ZSCORE/SLOPE/RESI`；导出器也会对动态窗口、非正整数窗口、超过 120 日的回看窗口和越界分位数失败。
与 AlphaMining 的跨股可比性规则一致，原始价格水平必须转为收益率/比值/归一化价差，成交量也必须先相对自身历史归一化。

- train 和 valid 均通过 coverage / 有效日期 / 中位截面数检查；
- train `|RankIC| ≥ 0.02`、`|RankICIR| ≥ 0.1`；
- pooled(train∪valid) 使用相同门槛；
- valid 没有独立同号要求；
- valid Rank 暴露相关性上限 0.7。

## 3. 冻结并导出因子库

```bash
.venv/bin/python scripts/export_alphamining_library.py
```

输出：

- `.../export/alphaagent_registry.json`：AlphaMining `load_factor_specs` 可直接读取；
- `.../export/manifest.json`：协议快照、因子数、registry SHA256、`contains_test_metrics=false`。

默认遇到一个不可移植旧因子就失败，防止静默改变语义。只有迁移旧库时才使用
`--skip-incompatible`；正式实验建议重新按对齐模式挖掘。

## 4. Validation 对比

公共入口实际调用指定 AlphaMining 仓库里的 `scripts/run_backtest.py` 两次，因此两套因子使用完全
相同的数据处理、Ridge、TopkDropout、成交价和成本。validation 子进程会把 Qlib handler 的读取上限
临时改为 valid end，避免 AlphaMining 默认复用 handler 时预读 test 区间：

```bash
.venv/bin/python scripts/public_evaluate.py \
  --alphamining-repo /path/to/alpha_mining \
  --segment valid
```

输出 `comparison.csv`、`comparison.md`、`comparison.png`，包含因子数、10 日 IC/RankIC、净 AR/AER、
Sharpe/IR、回撤、CR、换手和累计净值/超额曲线。

## 5. 最终 public test（只运行一次）

冻结候选库和实验决策后才运行：

```bash
.venv/bin/python scripts/public_evaluate.py \
  --alphamining-repo /path/to/alpha_mining \
  --segment test \
  --public-test
```

三重守卫会阻止泄漏：搜索 panel 最大日期硬限制为 valid end；挖掘工具没有 test split；公共 test
要求显式 `--public-test`，并核对冻结 manifest 中的 registry SHA256。不要根据 test 结果返回搜索或
修改因子；若修改，必须视为新实验并重新记录。

## Zero-shot

CSI500/SPY 应作为协议的新版本和新的最终评估运行，不能复用本协议名。尤其 SPY 不是横截面
CSI300 任务：需要先明确是单资产择时、S&P 500 成分股横截面，还是跨市场迁移，再固定对应的
universe、benchmark、交易日历和费用。当前实现刻意不允许在本 YAML 中把 `csi300` 直接改成
`csi500` 后仍声称同一协议。
