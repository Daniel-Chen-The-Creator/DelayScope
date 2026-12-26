# DelayScope 中文快速上手

用两路合成信号测整数采样时延。先看一个能测准的例子，再改变回声强度，看最大的相关峰何时会误导你。

[一页英文报告](output/pdf/DelayScope.pdf) · [英文 README](README.md) · [结果汇总](output/summary.csv) · [原始记录](output/trials.csv)

## 1. 在 Mac 上启动

解压 ZIP 后，在终端输入 `cd `，把解压出的 DelayScope 文件夹拖进终端，按回车。用 `python3 --version` 确认版本至少为 3.10。下面各段都在这个目录执行。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m delayscope demo --delay 12
```

第一次安装依赖可能需要联网。装好后可完全离线运行，只用 NumPy 和 Matplotlib。下次打开终端进入项目目录，重新执行 `source .venv/bin/activate` 即可。交付版已在 Linux x86_64 上验证，未在 macOS 真机运行。

`direct` 和 `fft` 各输出一行。默认情况下两者都应给出 `+12 samples` 和 `+0.250000 ms`。正号表示 y 比 x 晚，因为 12 ÷ 48000 × 1000 = 0.25 毫秒。试试 `--delay -12`，观察符号。生成信号时空出来的部分补零，移出帧的样本不会从另一端绕回来。

## 2. 一条命令复现实验

```sh
python3 reproduce.py
open scratch/replay/pdf/DelayScope.pdf
```

第二行是 macOS 的打开文件命令。也可以直接双击 PDF。脚本先运行自动化测试，再生成信号、统计误差、测量耗时并绘图，最后从磁盘读取 CSV 独立复核。默认写入 `scratch/replay/`，交付结果保存在 `output/`。如需保留多次实验，用 `python3 reproduce.py --out scratch/run2` 指定新目录。

| 想看什么 | 交付文件 |
|---|---|
| 命令、测试名和退出码 | [run.log](output/run.log) |
| 每个种子、真值、估计值、误差、峰值差距 | [trials.csv](output/trials.csv) |
| 分场景、分算法的统计 | [summary.csv](output/summary.csv) |
| 机器、版本、种子和设置 | [run.json](output/run.json) |
| 每批耗时和不同帧长的中位数 | [timings.csv](output/timings.csv) 与 [benchmark.csv](output/benchmark.csv) |
| 波形、噪声、失败案例、回声、窄带、耗时 | [图表和示例信号](output/figures/) |

每档使用 520 个固定种子。两种算法共用同一对输入，先估计，再拿真值打分。噪声按各自干净通道全帧均方功率设定，两路独立，遮断在加噪之后执行。开发示例用 0 至 31，留出评估用 10000 至 10519。多个条件会复用相同种子，便于配对比较。

**读表时先看分母。** `valid_rate` 用全部帧，`exact_rate` 和 `within_one_rate` 用所有有真值的帧，估计无效也计为未命中。`median_abs` 和 `p95_abs` 只用有效且有真值的帧，单位是采样点。静音没有真值，空白表示该指标不适用。`echo_hits` 只统计回声场景选中 +22 的次数。

## 3. 复现三个容易误读的结果

```sh
python3 -m delayscope demo --seed 10010 --delay -22 --snr -10 --out scratch/miss
python3 -m delayscope demo --seed 10000 --delay -32 --tone --out scratch/tone
python3 -m delayscope demo --seed 7 --delay 42 --out scratch/outside
```

每条命令在指定目录生成 `demo.png`、`demo_xy.csv` 和 `demo.csv`。它们分别是图、两路原始采样和逐个延迟的两种相关值。

- **噪声**。第一例把 −22 估成 +4。峰值差距约 36.9%，它表示最高峰相对次高峰分开多少，不能当作正确概率。−10 dB 完整帧有 18 次估错，比例不到 5%，所以 P95 仍为 0。
- **周期歧义**。4 kHz 正弦波在 48 kHz 采样下每 12 点重复一次。第二例中 −32、−20、−8 并列，规则选绝对值最小的 −8。绝对值也相同则选带符号数值更小的那个。
- **窗口限制**。第三例真值为 +42，算法只搜索 −32 到 +32。即使返回有效数值，也只是窗内最强峰。仅凭这个数值无法可靠判断真值在窗外。静音或单路失效则返回无效状态，不能填成零时延。

## 个人实验

只改回声增益 `--echo-gain`。先写下预测，增益刚超过 1 时，+22 一定会立刻超过 +6 吗？再固定种子、直达时延和回声时延，运行下面的命令。

```sh
for gain in 0.95 1.00 1.005 1.01 1.05
do
  echo "gain=$gain"
  python3 -m delayscope demo --seed 7 --delay 6 --echo-delay 22 --echo-gain "$gain" --out "scratch/gain-$gain"
done
```

记下每次选中的峰与 `margin`，在对应的 `demo.csv` 里对比 +6 和 +22 两行。两条路径移出帧尾的样本数不同，等幅时保留下来的能量也可能不同。再换种子检查切换位置是否稳定。该实验只使用合成数据。
