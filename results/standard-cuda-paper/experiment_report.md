# 实验报告

配置 **standard** · 后端 **cuda** · 模式 **paper**

Python 3.11.18，PyTorch 2.11.0+cu128，CUDA 12.8。GPU NVIDIA GeForce RTX 4060 Laptop GPU，物理显存 8188 MiB。

- **debug** 已完成的对照（含已运行后端及理论界）为 geometry 9 项，deterministic 106 项，stochastic 30 项，transformer 6 项，ablation 18 项。
- **standard** 已完成的对照（含已运行后端及理论界）为 geometry 27 项，deterministic 159 项，stochastic 450 项，transformer 18 项，ablation 30 项。
- **extended** 已完成的对照（含已运行后端及理论界）为 geometry 未运行，deterministic 未运行，stochastic 未运行，transformer 未运行，ablation 未运行。

## 结果

- **geometry** 的示例设置为 algorithm=cubic, condition_input=100, measured_device=cpu, series=orthogonalization, shape=256x256, step=5。normalized_gram_error 均值 25.4195，样本标准差 1.05e-05，有效重复 3。完整对照见汇总 CSV。
- **deterministic** 的示例设置为 algorithm=adamuon, objective=quadratic。gap 均值 0.0693677，样本标准差 0.001941，有效重复 3。完整对照见汇总 CSV。
- **stochastic** 的示例设置为 algorithm=adamuon, noise=0.5, objective=quadratic。gap 均值 0.156457，样本标准差 0.00388，有效重复 5。完整对照见汇总 CSV。
- **transformer** 的示例设置为 algorithm=adamuon, steps=2000。val_loss 均值 1.61636，样本标准差 0.03862，有效重复 3。完整对照见汇总 CSV。
- **ablation** 的示例设置为 algorithm=ablation variant, factor=ns_steps, variant=1。gap 均值 0.000327928，样本标准差 0.0002227，有效重复 3。完整对照见汇总 CSV。

## GPT 标准配置预算

12 步实测外推为约 0.51 小时，包含学习率搜索、最终训练及评估估计。短测后的稳态步时用于外推，保存检查点和启动的开销未单独估计。


## 运行状态

所选配置与后端没有记录到失败的运行。

## 实验范围

调试配置用于端到端核验，少量种子不足以支持稳健的算法排序。字符级小模型结果限于给定数据、模型规模与训练预算。理论曲线只对应精确 SVD、无动量且无权重衰减的确定性实验。
