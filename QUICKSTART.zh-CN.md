# DelayScope 中文快速上手

给两路合成信号加上已知的时间差，再看算法能不能找回它。最值得先试的是强回声。直达信号在 +6 点到达，回声在 +22 点到达，相关峰最高的位置可能落在第二条路径上。

[一页英文报告](output/pdf/DelayScope.pdf) · [英文 README](README.md) · [实验设置](docs/methods.md) · [结果表](output/policies.csv) · [验证日志](output/run.log)

## 1. 在 Mac 上启动

解压 ZIP 后，在终端输入 `cd `，把 DelayScope 文件夹拖进终端并按回车。用 `python3 --version` 确认版本至少为 3.10。以下命令都在项目根目录执行。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m delayscope demo --delay 12
```

首次安装依赖可能需要网络。安装完成后只用 NumPy 和 Matplotlib，可离线运行。再次打开终端并进入项目目录后，执行 `source .venv/bin/activate` 即可。已在 Linux x86_64 验证，尚未在 macOS 真机运行。

先看最后四行。干净信号应测得 `+12 samples`，即 `+0.250000 ms`。正号表示 y 比 x 晚。换成 `--delay -12` 看看符号。平移超出帧边界的部分会被截掉，空出来的位置补零。

## 2. 看四种规则如何选峰

```sh
python3 -m delayscope demo --seed 7 --delay 6 --echo-delay 22 --echo-gain 1.5 --out scratch/echo
open scratch/echo/demo.png
```

第二行是 macOS 的打开文件命令。图上黑点是真值，浅蓝菱形是所选估计。默认绘制 `guarded`。加上 `--policy strongest` 以及不同的 `--out` 目录，就能对照两种决定。控制台会先检查三种相关实现是否一致，再列出四种规则的结果。

| 输出 | 规则 | 本例 |
|---|---|---:|
| `strongest` | 取正相关最高的峰 | +22 |
| `gated` | 最高峰超过独立噪声校准的门槛才接受 | +22 |
| `half` | 从左到右取第一个达到最高峰一半的局部峰 | +6 |
| `guarded` | 排除弱峰和多峰歧义，再取最早达标的峰 | +6 |

`weak_peak` 表示峰值证据不足，`ambiguous` 表示多个峰难以区分。无效结果没有时延值。`0 samples` 是有效的零时延。峰值差距 `margin` 只描述最高峰与次高采样点的分离程度，不能当作正确概率。

## 3. 从原始记录复现一个决定

在 [逐组记录](output/decisions/) 里选择一行，复制 `case` 和 `seed`。下面的命令回放同一组信号的第一帧与前八帧。

```sh
python3 -m delayscope replay block_echo_-10dB_g1.5_d16_k1 --seed 60000 --out scratch/one
python3 -m delayscope replay block_echo_-10dB_g1.5_d16_k8 --seed 60000 --out scratch/eight
```

这个例子里直达路径的延迟是 0，回声在 +16。只看第一帧时四种规则都选了回声。八帧后，`guarded` 和 `half` 找到了零时延。

每个目录都有 `demo.png`、`demo_xy.csv`、`demo.csv` 和 `demo.json`，分别是对照图、两路原始采样、三种实现逐延迟的相关值，以及参数和决策记录。多帧时，每 2,048 行采样为一帧，相关表记录逐帧归一化后的平均曲线。波形图只画第一帧开头的 96 个点。

在 −10 dB、回声振幅为直达信号 1.5 倍的 520 组配对实验中，平均 1、4、8 帧时，`strongest` 分别测对 92、28、4 组，`guarded` 分别测对 42、406、514 组。平均八帧需要约 341.3 毫秒信号，假定这段时间两条路径不动。去掉回声后，八帧的 `strongest` 测对了全部 520 组。[查看对照图](output/figures/averaging.png)

## 4. 读懂误报和拒绝

```sh
python3 -m delayscope demo --null colored --seed 70007
python3 -m delayscope demo --null colored --seed 70007 --calibration colored
python3 -m delayscope demo --colored --snr -10 --delay 6 --calibration colored
```

前两条只改变校准背景。输入是两路互不相关的有色噪声，没有真实延迟，任何输出都算误报。在种子 70007 上，白噪声校准给出的 +25 是误报。切换到有色噪声校准后，`gated` 和 `guarded` 都拒绝给出数值。第三条加入共享信号。校准背景越贴近噪声，可能越能抑制误报，也可能漏掉微弱信号。[查看有色噪声实验](output/figures/rejection.png)

阅读 [策略表](output/policies.csv) 时，先区分分母。

- `coverage` 是给出结果的比例，`false_accept_rate` 是无可测路径时仍给出结果的比例。
- `exact_rate` 和 `within_one_rate` 以全部有真值的试验为分母，拒绝也算未命中。`accuracy_if_accepted` 只计算有真值且给出结果的试验。
- `median_abs`、`p95_abs`、`p99_abs` 和 `max_abs` 只统计有真值且给出结果的绝对误差，单位为采样点。空白表示没有可用分母。
- `echo_hits` 统计选到回声的次数，`premature` 统计早于直达路径的次数。`wins_vs_strongest` 和 `losses_vs_strongest` 统计同一输入下仅一方测对的次数。

## 5. 一条命令复现全部结果

```sh
python3 reproduce.py --full
open scratch/replay/pdf/DelayScope.pdf
```

默认写入 `scratch/replay/`，保留交付的 `output/`。脚本依次运行测试、生成实验与图表、核对结果，在 `run.log` 记录每步的退出码。`--full` 会用独立实现逐一检查 185,120 个决策。去掉它可以缩短验证时间。用 `--out scratch/run2` 保留另一轮结果。只想验证原文件或重绘报告时可分别执行以下两条命令。

```sh
python3 -m delayscope.audit output --full
python3 -m delayscope report --out scratch/brief.pdf
```

| 资料 | 文件 |
|---|---|
| 原版 24 个条件 | [逐次估计](output/trials.csv) · [基线统计](output/summary.csv) |
| 新增 89 个条件 | [逐组记录](output/decisions/) · [四种决策的统计](output/policies.csv) |
| 校准和门槛敏感性 | [独立噪声峰值](output/calibration.csv) · [六档分位数](output/thresholds.csv) |
| 性能 | [计时原始值](output/timings.csv) · [中位数与四分位数](output/benchmark.csv) |
| 复核 | [运行环境、参数与种子](output/run.json) · [文件校验值](output/checksums.sha256) |

## 个人实验

**先预测，再运行。** 保持种子、信噪比和回声强度不变，只把 `--drift` 从 0 改成 1。每帧两条路径都晚一个采样点，八帧后直达路径从 +6 移至 +13。你预计平均曲线还能测准最后一帧吗？哪个规则可能拒绝给出延迟？

```sh
for drift in 0 1
do
  python3 -m delayscope demo --seed 7 --delay 6 --echo-delay 22 --echo-gain 1.5 --snr -10 --frames 8 --drift "$drift" --out "scratch/drift-$drift"
done
```

先对比两张 `demo.png` 的峰宽和虚线门槛，再检查 `demo.csv` 中最后一帧的真值位置。换种子重复实验。这个扩展测试模拟逐帧整数移动，不能代替连续时钟漂移或硬件实测。

还可以执行 `python3 -m delayscope sweep --seed 7 --out scratch/sweep`，查看两条路径几乎等强时，最强峰从 +6 跳到 +22 的位置。
