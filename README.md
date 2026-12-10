# Muon 系列优化算法实验平台

本项目实现 Muon、NorMuon、AdaMuon、NAMO 和 Muon²，并在相应实验中以 AdamW、SGD 或精确 SVD 正交化版本作为对照。可以运行矩阵谱分析、确定性优化、随机梯度优化、字符级 Transformer 训练和参数消融。

## 安装

以下命令以 Windows PowerShell 为例，从仓库根目录运行。原实验环境使用 Python 3.11.18、PyTorch 2.11.0+cu128 和 CUDA 12.8。

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
& $python check_env.py
& $python -m pytest tests -q
```

只有 CPU 时，使用 `https://download.pytorch.org/whl/cpu` 安装 PyTorch，并在下面的实验命令中指定 `--device cpu`。CUDA 设备支持 BF16 时，语言模型的 `precision: auto` 使用 BF16 混合精度，否则使用 FP32。

测试覆盖解析梯度、矩阵正交化、优化器更新及训练恢复。可选的官方实现比对需要 Git。运行 `& $python fetch_references.py` 下载固定版本的参考源码，或用环境变量 `MUON_REFERENCE_ROOT` 指向已有检出。缺少参考源码时会跳过相应测试。来源与实现版本见 [算法笔记](docs/algorithm_notes.md)。

## 运行实验

项目附有 Tiny Shakespeare 字符语料。首次运行语言模型实验前，执行数据准备命令校验 SHA-256，并生成训练、调参与验证集的切分信息。语料缺失时，脚本会从原始地址下载。

```powershell
& $python prepare_data.py --dataset shakespeare
& $python benchmark.py --experiment all --config debug --device auto --resume
```

`debug` 用较小的矩阵和单个种子检查流程。`standard` 是正式配置，数学实验每组通常运行 1000 步，字符级 Transformer 每个优化器运行 3 个种子、每个种子训练 2000 步。`extended` 在标准配置上增加矩阵尺寸、种子或搜索范围。可以用以下命令运行标准实验和扩展消融。

```powershell
& $python benchmark.py --experiment all --config standard --device cuda --mode paper --resume
& $python benchmark.py --experiment ablation --config extended --device cuda --mode paper --resume
```

| `--experiment` | 实验内容 |
| --- | --- |
| `geometry` | 构造指定奇异值谱的矩阵，测量正交化误差、行范数差异和耗时 |
| `deterministic` | 比较标准二次、病态二次、光滑非凸和低秩矩阵分解，另含精确 SVD 理论上界对照 |
| `stochastic` | 向真实梯度加入不同强度的随机噪声，记录目标差距、尾段波动和 NAMO 自适应尺度 |
| `transformer` | 对比字符级 Transformer 的验证损失、困惑度、吞吐率和峰值显存 |
| `ablation` | 比较 Newton–Schulz 步数、自适应粒度和处理位置，扩展配置补充动量、符号变换和精度 |

`--mode paper` 使用原实验设置。`--mode controlled` 统一动量、正交化与形状缩放，用于比较自适应机制。随机化、学习率选择和计时规则见 [实验协议](docs/experiment_protocol.md)。

如需单独验证训练入口，可运行：

```powershell
& $python train.py --optimizer muon --config debug --device auto --seed 42 --steps 4 --resume
```

`--optimizer` 可选 `adamw`、`muon`、`normuon`、`adamuon`、`namo`、`muon2`。`--lr` 和 `--precision` 分别覆盖学习率与精度。传入 `--steps` 的训练会标记为短测。`--resume` 根据配置、源码摘要和环境匹配运行记录。中断的 Transformer 训练在有匹配的 checkpoint 时可以续跑。

## 查看实验结果

| 路径 | 内容 |
| --- | --- |
| [标准 CUDA 实验](results/standard-cuda-paper/) | 五项实验的汇总 CSV、逐次统计和训练预算报告 |
| [扩展 CUDA 消融](results/extended-cuda-paper/) | 扩展消融的汇总 CSV 与实验报告 |
| [逐次运行记录](results/runs/) | 846 条标准配置记录及 90 条扩展消融记录，含运行配置、原始指标和日志 |
| [标准实验图](figures/standard/cuda-paper/) · [扩展消融图](figures/extended/cuda-paper/) | 已生成的 PDF 和 PNG 图 |

每次运行会生成独立的记录目录，其中 `status.json` 和 `config.yaml` 记录状态、参数及环境，`metrics.csv` 保存原始指标，`stdout.log` 保存运行日志。调参汇总任务另有 `selection.csv`。

从随包运行记录可重新汇总并绘图。设备、配置和模式应与归档一致。以下命令需要可用的 CUDA 环境。

```powershell
& $python benchmark.py --plot-only --config standard --device cuda --mode paper
& $python benchmark.py --plot-only --config extended --device cuda --mode paper
```

重新汇总会在 `results/` 根目录写入汇总 CSV，在 `figures/` 下更新对应图表，并在 `paper/tables/` 下生成供排版使用的 LaTeX 表格。归档表格数据可直接在相应的 `*_summary.csv` 中查看。

## 源码目录

| 路径 | 内容 |
| --- | --- |
| [benchmark.py](benchmark.py)、[train.py](train.py) | 实验调度和单模型训练入口 |
| [configs/](configs/) | 调试、标准和扩展实验配置 |
| [optimizers/](optimizers/) | 优化器及正交化算子 |
| [objectives/](objectives/)、[models/](models/) | 优化目标和字符级 Transformer |
| [experiments/](experiments/)、[utils/](utils/) | 实验实现、记录、统计与绘图 |
| [tests/](tests/) | 单元测试与可选的官方实现比对 |
