# 算法来源与实现

本文将 \(G\) 记作当前梯度，\(M\) 记作一阶矩，\(V\) 记作二阶矩，\(P\) 记作正交化算子。\(r,c\) 为 PyTorch 权重的行数和列数。默认有限步算子为五次多项式，\(\epsilon_{\rm NS}=10^{-7}\)。矩状态使用 FP32。BF16 选项影响 NS 内部运算，SVD 使用 FP32。零矩阵返回零。SVD 对低于阈值的奇异值保留零空间，阈值为 \(\sigma_{\max}\max(r,c)\epsilon_{\rm fp32}\)。

## Muon

- `optimizers/muon.py` 使用作者仓库的 EMA \(M_t=\beta_1M_{t-1}+(1-\beta_1)G_t\)，默认先对 \((1-\beta_1)G_t+\beta_1 M_t\) 正交化，再乘 \(\sqrt{\max(1,r/c)}\)。没有二阶矩或偏差修正。权重乘 \(1-\eta\lambda\)，随后加入更新。单机版限制二维参数，缺失梯度时跳过参数。核对 `muon.py::muon_update` 及 `SingleDeviceMuon`。 [Muon 原作者说明](https://kellerjordan.github.io/posts/muon/) · [官方源码 f98f1ca，MIT](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- *Muon is Scalable for LLM Training* 的 Moonlight 版本在训练中加入解耦衰减并将学习率乘 \(0.2\sqrt{\max(r,c)}\)，使理想极分解方向的逐元素 RMS 约为 0.2。该比例与本项目 Muon 默认形状缩放对应不同的版本。 [arXiv v1，§2](https://arxiv.org/abs/2502.16982) · [Moonlight c2ad5b2，MIT](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)

## NorMuon

- `optimizers/normuon.py` 按算法 1 使用 EMA，取 \(O=P(M_t)\)，对每行计算 \(v_t=\beta_2v_{t-1}+(1-\beta_2)\operatorname{mean}_{j}O_{ij}^2\)。除以 \(\sqrt v+10^{-10}\) 再 RMS 对齐至 0.2。没有偏差修正。权重衰减为解耦形式。
- 作者仓库的 `normuon_update` 默认使用 Nesterov，按正交化前后更新的 Frobenius 范数比保留行归一化前的整体更新范数，再使用 Muon 形状缩放。`source="upstream"` 使用这一路径。 [原文 v1，算法 1](https://arxiv.org/html/2510.05491v1) · [ICML 2026](https://proceedings.mlr.press/v306/li26dh.html) · [官方源码 c6989a8，MIT](https://github.com/zichongli5/NorMuon/blob/c6989a8354730695d9f5a9faa6c55eeb24865209/normuon.py)

## AdaMuon

- `optimizers/adamuon.py` 按算法 1 计算 \(M=\beta_1 M_{\rm old}+G\)，取 \(O=P(\operatorname{sign}M)\)，逐元素以 \(\beta_1\) 更新 \(V\) 并除以 \(\sqrt V+10^{-8}\)。方向 RMS 对齐至 0.2，权重解耦衰减。附录 B 解释省略偏差修正的原因。实现对 RMS 分母加 \(\epsilon\)，使零方向保持零。
- 官方 `AdaMuon.step` 默认先取 \(G+\beta_1 M\)，BF16 路径中的二阶矩也以 BF16 更新。`source="upstream", precision="bf16"` 模拟该数值路径。参考测试把单进程通信替换为本地张量复制。论文附录 C 的下降与 PL 结论适用其明确的有界预条件、方向对齐和光滑性假设。 [原文 v3，算法 1 与附录 B–C](https://arxiv.org/html/2507.11005v3) · [官方源码 9c1ba5b，Apache-2.0](https://github.com/Chongjie-Si/AdaMuon/blob/9c1ba5be86ebd7dd7464a0bc43b28daccf40279e/adamuon.py)

## NAMO

- `optimizers/namo.py` 使用 EMA 与 \(v_t=\beta_2 v_{t-1}+(1-\beta_2)\|G_t\|_F^2\)。正交化后的矩阵乘 \(\alpha_t=\sqrt{1-\beta_2^t}\|M_t\|_F/[(1-\beta_1^t)(\sqrt{v_t}+10^{-8})]\)。原论文算法 1 不含 Nesterov、形状缩放、衰减或截断。项目对 GPT 实验显式加统一解耦衰减，数学基准默认关闭。
- 官方 `src/namo.py::NAMO.step` 以可选 Nesterov 方向作为分子与正交化输入。采用 \(0.2\sqrt{\max(r,c)}\) 形状缩放，分别将自适应学习率及形状缩放后的学习率截断至 1，前者用于权重衰减。兼容路径通过 `source="upstream"` 选择。文献定理 3–4 的相关假设见理论笔记。 [原文 v2，算法 1 与 §3.1](https://arxiv.org/html/2602.17080v2) · [官方源码 344d11f，MIT](https://github.com/minxin-zhg/namo/blob/344d11f983f851893c3af3a8588fce6ba24dd80b/src/namo.py)

## Muon²

- `optimizers/muon2.py` 使用梯度及梯度平方的 EMA，正交化 \(M/(\sqrt V+10^{-8})\)，没有偏差修正或 Nesterov。用作者代码的 \(\sqrt{\mathrm{fan\_out}/\mathrm{fan\_in}}=\sqrt{r/c}\) 解读形状比例。论文算法 1 写成对其 \(n\times m\) 记号的 \(\sqrt{m/n}\)。本项目在 GPT 中采用仓库的默认解耦权重衰减形式，实验的实际衰减系数由配置指定。论文 §3.4 的谱结论依赖相应的条件，不能单独给出优化目标的全局收敛结论。 [原文 v3，算法 1、§3.4](https://arxiv.org/html/2604.09967v3) · [作者项目页](https://alvin-zyl.github.io/muon2/) · [官方源码 2d1c2d6，MIT](https://github.com/alvin-zyl/Muon2/blob/2d1c2d67be00c755bde7fda62c019f224864af90/utils/optim/muon2.py)

## 对照、实验模式与参考测试

- AdamW 由 PyTorch 提供，使用逐元素矩估计、偏差修正和独立权重衰减。本项目用 \((0.9,0.95)\) 作为统一基准。 [AdamW 原文 v3](https://arxiv.org/abs/1711.05101)
- `paper` 默认采用上述论文公式或对应作者代码。 `controlled` 统一第一矩 EMA、无 Nesterov、五次 NS 与 \(\sqrt{\max(1,r/c)}\) 形状比例，去掉额外 RMS 对齐，保留需要检验的归一化或预条件机制。消融变体只用于实验五。
- GPT 的前向结构参考 nanoGPT 的字符级配置，因果注意力使用 PyTorch 原生接口。数据采用 char-rnn 发布的 Tiny Shakespeare，以 SHA-256 固定内容。 [nanoGPT 3adf61e，MIT](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) · [Tiny Shakespeare 数据](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
- 仓库代码用于公式核对和可选数值比对。测试直接从固定检出加载官方函数，绕过 `torch.compile` 包装以运行相同原生算子。核心实现按公式编写，未复制完整的第三方优化器文件。相关授权以各原始仓库的 LICENSE 为准。
