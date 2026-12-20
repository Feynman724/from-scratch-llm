# 从零手搓现代语言模型：在 4 张 RTX 4090 上实测 Scaling Law、拆零件实验室、数据配比与泛化边界

> **研究记录 · N1 AI School Month 1 深度扩展实验**  
> **实验平台**：`s115`（4× RTX 4090 48GB，PyTorch 2.7.0 + CUDA 12.8）  
> **总实验规模**：**26 组从零预训练语言模型**（累计处理 **~98 亿 tokens**，涵盖 FineWeb-Edu 22.4 亿 / 真实 GitHub Python 9.2 亿 / TinyStories 1.35 亿 / Score≥4 精选 3.13 亿）+ **Grokking 与多位数算术泛化实验** + **全量 10,042 条 HellaSwag 与 2,376 条 ARC-Easy 评测**。  
> **完整代码与原始日志**：[n1-llm-scaling-lab](..)（含全部 26 组逐 step `metrics.jsonl`、[eval_results.json](eval_results.json) 与 [generalization_lab.json](generalization_lab.json)）

---

这篇文章从几个最朴素、但也最容易被教程含糊带过的问题开始：

- 手头有限的实验室显卡和 Colab 算力，到底能从零训出多大、多聪明的模型？为什么不把不同机房的两台服务器拼成分布式一起训？
- 训练计算量（FLOPs）、训练步数、学习率和每个阶段的评测指标到底怎么定？哪些超参数真的遵循 Scaling Law？
- 如果把现代 Transformer 的核心零件（残差、RMSNorm、RoPE、MLP、Attention、多头、SwiGLU、文档掩码）一个个拆掉，模型会坏成什么样？
- 数据配比、质量筛选、数据重复到底怎么影响模型？以及——**什么才是真正的泛化？分布内（ID）泛化和分布外（OOD）泛化的边界究竟画在哪里？**

为了不靠背论文下结论，我们在 `s115` 的 4 张 RTX 4090 上连续满载跑完了 **26 组严格控制变量的从零预训练模型**和 **4 组泛化机制实验**。下面所有曲线、数字、反直觉现象和踩过的系统坑，全部来自真实跑出来的日志。

---

## 1　先算账：手头有限算力到底能训多大的模型？

动手写第一行 `nn.Linear` 之前，必须把**显存上限**和**算力时间上限**彻底分开。新手最容易把“微调能跑 70B”和“从零预训练能训 70B”混为一谈：

- **微调（SFT / LoRA / QLoRA）卡的是显存**（放得下就能跑）；
- **从零预训练（Pre-training）卡的是算力与时间**——按 Chinchilla 算力最优配比 $D \approx 20N$，总计算量 $C \approx 6ND = 120N^2$，**模型参数量每翻一倍，从零训到收敛的时间会变成 4 倍**。

### 1.1 手头三套算力实盘对比

| 算力平台 | 硬件配置与总显存 | 有效 BF16 训练算力 | 可用时长 / 本次实测状态与分工 |
| :--- | :--- | :--- | :--- |
| **`s115`（自有主力）** | 4× RTX 4090 48GB（共 **192 GB**） | 单卡 FP32 累加峰值 165.2 TF<br>实测 4 卡合计 **~260–320 TF** | 不消耗计算单元、不断连；本次全部 26 组模型与泛化实验的主战场 |
| **`zx-pro6000`（实验室大显存）** | 2× RTX PRO 6000 Blackwell 96GB（共 **192 GB**） | 2 卡 BF16 ~500 TF<br>（FP8 可达 ~850–950 TF） | 单卡 96 GB 适合大显存与长上下文；本次探测期间 SSH 握手超时且此前双卡 97% 占满/根盘告警，故不抢占 |
| **Colab Pro+ / AI Ultra（2,500 单元）** | 全系解锁：G4 (RTX PRO 6000 96G)、H100 (80G)、A100、TPU v6e-1 (32G) | G4 ~230–260 TF<br>H100 ~350–420 TF<br>v6e-1 ~350–400 TF | 按社区均值估算：H100 (~18 单元/h) ≈ 138h；**G4 (~8.9 单元/h) ≈ 280h（显存更大且单位算力比 H100 更划算！）**；v6e-1 (~4.1 单元/h) ≈ 600h（需 JAX） |

以 `s115`（4× RTX 4090）按 Chinchilla 最优 $D = 20N$ 算账：
- **15M – 60M**：15 分钟到 2 小时训完，是做**架构消融、拆零件、超参扫描和 Scaling Ladder** 的黄金甜点；
- **125M – 500M**：2 小时到 1 天训完，能跑出真正具备科普问答与连贯生成能力的现代小模型；
- **1B – 1.5B**：连续挂机 **3–7 天**，是单机实验室从零预训练的务实天花板；
- **3B / 7B**：靠 FSDP/ZeRO-3 显存塞得下（192 GB ÷ ~18 B/param ≈ 7–8B），但从零预训练分别要 **1 个月 / 5 个月**，时间上不现实；若改做开源模型微调，则 192 GB 显存可轻松做 4B–8B 全参 SFT 或 32B–70B LoRA/QLoRA。

> [!NOTE]
> **容易踩的认知坑**：Chinchilla 最优（$20N$ tokens）训出的 1B 模型只看过 20B tokens，远不如喂过数万亿到 18 万亿 tokens（重度过训练 $1000N\text{–}10000N$）的 Llama-3.2-1B 或 Qwen2.5-0.5B。如果推理部署优先，把算力集中去**过训练一个 200M–500M 模型**往往比欠训练的 1B 更实用。

### 1.2 为什么不把 `s115` 和 `pro6000` 拼成跨机同步分布式？

很多人第一反应是“把两台服务器 6 张卡合体训一个更大的模型”，但物理带宽账算完就会立刻打消念头：
1. **跨机带宽差了 100–400 倍**：集群多机训练依赖 InfiniBand / RoCE（25–50 GB/s），而两台实验室服务器跨网段且走非标映射端口。即便打通校园千兆网（~110 MB/s），训一个 500M 模型每步 DDP AllReduce 传 ~2 GB 梯度光等网线就要 **~18 秒**，而 GPU 算完前向+反向不到 **1 秒**——6 张卡 95% 的时间都在发呆。
2. **严重异构导致的木桶效应**：4090（Ada `sm_89`，48 GB）和 PRO 6000（Blackwell `sm_120`，96 GB）算力差 2 倍以上，强同步 DDP 会让快卡每步空等慢卡，且跨代 CUDA/NCCL 极易崩。
3. **正确用法**：要么**任务级并行**（各跑各的对照实验或 Scaling Ladder 不同档位，0 通信损耗），要么改用 DeepMind 的 **DiLoCo（低通信分布式）**——各自本地训 100–500 步再跨网同步一次伪梯度，把通信频率砍掉上百倍。

### 1.3 本次实战在 `s115` 踩过并现场排掉的 3 个真实系统坑

做大规模实验，系统工程决定你能不能把算力真正吃满。这轮我们在 `s115` 上连续排掉了三个极有代表性的生产坑：

1. **机械硬盘 RAID 阻塞（`folio_wait_bit_common`）**：`/mnt/data` 是 33 TB 机械硬盘阵列，高并发分词写盘时 `sda/sdb` 飙到 `99.7%` 满载，连新进程 `import torch` 都被卡在 `D` 状态。把 Parquet 批读步长从 1 个 Row-Group 调到 **48 个 Row-Group** 喂满 48 个 CPU 核后，分词速度飙升至 **1,530 万 tokens/秒**（单个 7.5 亿 token 分片仅耗时 **49.1 秒**）。
2. **NVIDIA 580 驱动 + NCCL 2.26.2 在 RTX 4090 上的段错误**：启动 `127M` 双卡 DDP 时 `all_reduce` 直接触发 `SIGSEGV (exitcode -11)`。用 `faulthandler` 定位为消费级 4090 缺乏数据中心 `cuMemCreate` 硬件支持，加上 `NCCL_CUMEM_ENABLE=0 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 后双卡 SHM 同步立刻稳定跑出 **`178.6k tok/s`（`46.7%` MFU）**。
3. **20 GB 根分区用户配额（`Errno 122: Disk quota exceeded`）→ 迁入 `/dev/shm` 内存盘**：最初把 4.2 GB `train.bin` 放 `/tmp` NVMe 上加速，结果触发账号在 `/` 分区的 20 GB 硬配额。查 `df -h /dev/shm` 发现机器有 **239 GB 空闲内存盘**，于是最终架构定型为：**全部 36 亿热训练 tokens 驻留 `/dev/shm`（零配额、零磁盘 IO、纯内存带宽），所有 BF16 Checkpoint 原子写入 `/mnt/data`（608 GB 空闲配额）**。

---

## 2　怎么确定计算量、步数、学习率与训练指标？哪些超参遵循 Scaling Law？

### 2.1 从第一性原理推导计算量（为什么是 $6ND$？）

大模型 90% 以上的算力消耗在矩阵乘法。一次 $(M, K) \times (K, N)$ 矩阵乘做 $MKN$ 次乘法和 $MKN$ 次加法，共 **$2MKN$ FLOPs**。对任意一层含 $P$ 个参数的线性权重，每流过 1 个 token：
- **前向传播**：算 $Y = XW$ → **$2P$ FLOPs**；
- **反向传播**：既要算输入梯度 $\nabla X = \nabla Y W^T$（$2P$），又要算权重梯度 $\nabla W = X^T \nabla Y$（$2P$）→ **$4P$ FLOPs**；
- **合计**：$2P + 4P = \mathbf{6P}$ FLOPs/token（若开启激活重计算 Activation Checkpointing，前向重算一遍，变为 **$8P$**）。

乘以总训练 Token 数 $D$，就得到经典的 $C \approx 6ND$。两个必须搞清的精确修正：
1. **Embedding 与 LM Head**：`tok_emb` 只是查表（~0 FLOPs），但输出层 `lm_head`（$d_{\text{model}} \times V$）每 token 都要做真实矩阵乘（$6 d_{\text{model}} V$）。因此权重共享（Weight Tying）时 $6N_{\text{total}}$ 恰好精确等于全部线性层计算量；不共享时则应算 $6(N_{\text{non-emb}} + d_{\text{model}} V)$。
2. **自注意力的 $O(T^2)$ 项**：因果 FlashAttention 跳过上三角，每 token 额外贡献约 $6 L \cdot d_{\text{model}} \cdot T$ FLOPs：

$$C_{\text{exact}} \approx D \cdot \Big(6 N_{\text{linear}} + 6 L \cdot d_{\text{model}} \cdot T\Big)$$

代入我们本次的 **`127M` 旗舰模型**（$N_{\text{linear}} = 126.7\text{M}, L=14, d=768, T=1024$）：线性层贡献 `7.60 × 10^8` FLOPs/tok（**92.0%**），注意力贡献 `6.61 × 10^7` FLOPs/tok（**8.0%**）。在 $T \le 2048$ 时用 $6ND$ 误差不到 10%；但当上下文拉到 $32\text{k}\text{–}128\text{k}$ 时，注意力项会反超线性层。

反过来，从手头显卡与时间确定预算的立项闭环则是：

$$C_{\text{budget}} = G \times \text{Peak\_TFLOPS} \times \text{MFU} \times t_{\text{sec}} \;\Longrightarrow\; N^* \approx \sqrt{\frac{C_{\text{budget}}}{120}},\quad D^* \approx 20 N^*,\quad \text{max\_steps} = \frac{D^*}{B_{\text{tok}}}$$

### 2.2 全阶段训练指标与学习率定法

| 训练阶段 | 核心目标指标 | 健康诊断指标（体检仪） | 实操避坑 |
| :--- | :--- | :--- | :--- |
| **Tokenizer** | 压缩率 `bytes/token`（本次 FineWeb-Edu `4.619`，Python 仅 `2.223`） | `<UNK>` 率 = 0、无损往返 | 绝不可混入验证集拟合 |
| **Pre-training** | **Val Loss (nats)**、**PPL** $= e^{\mathcal{L}}$、跨词表金标准 **BPB**（$\text{BPB} = \frac{\mathcal{L}_{\text{val}}}{\ln 2 \cdot (\text{bytes/tok})}$）以及下游零样本（HellaSwag / ARC-Easy） | Train-Val Gap、裁剪前 Grad Norm、$\lVert\Delta W\rVert/\lVert W\rVert$（甜点 `1e-3 ~ 5e-3`）、**Max Attention Logit**、MFU | **警惕评测集排序偏差！** 本次我们实测发现官方 HellaSwag Parquet 前 2,500 条 **100% 是 ActivityNet**（全集 10,042 条中仅占 32.3%），未打乱抽样会带来 3–4% 虚高，因此最终全部关键对比统一跑满全量 10,042 条 |
| **Mid-training** | 长上下文分段 Loss、大海捞针召回率、代码/数学专项 Loss | 扩窗后的短文本回退幅度 | 防“顾长失短” |
| **SFT** | **仅助手段 Masked Val Loss**（用户输入设 `ignore_index = -100`）、EOS 停止率、指令胜率 | 复读率、回答长度分布 | SFT Loss 过低往往是在背模板，反而掉泛化 |
| **RL / GRPO** | 可验证奖励 / 沙盒 Pass@1 | **KL 散度** $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$、策略熵、思维链长度 | 奖励高但 KL 飙升 = Reward Hacking |

### 2.3 哪些超参数遵循 Scaling Law？（哪些反而基本不变？）

- **明确遵循幂律（Power-Law）的超参**：
  1. **最优参数量与数据量（Chinchilla）**：$N^* \propto C^{\sim 0.5},\; D^* \propto C^{\sim 0.5}$；
  2. **最优验证 Loss**：$L^*(C) = L_\infty + A C^{-\gamma}$（$\gamma \approx 0.05\text{–}0.09$）；
  3. **临界 Batch Size**：$B^* \propto C^{\sim 0.30\text{–}0.38}$（DeepSeek LLM 拟合 $B_{\text{opt}} \propto C^{0.327}$）；
  4. **标准参数化 AdamW 最优学习率**：随模型宽度反比缩小（$\eta^* \propto d_{\text{model}}^{-1}$ 或 $C^{-0.12\text{–}0.15}$），固定规模增大 Batch 时按 $\eta^* \propto \sqrt{B}$ 放大；但采用 **μP** 或 **Muon（带 Moonlight 宽高比缩放 $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$）**后，隐藏层最优 LR 可近似跨尺度恒定（本次从 18M 到 127M 全部稳用 `muon_lr = 0.02 ~ 0.025`，仅 Embedding/Head 的 AdamW 从 `2.5e-3` 平滑降至 `1.2e-3`）；
  5. **最优词表大小（Tao et al., NeurIPS 2024）**：$V^* \propto N^{\sim 0.7}$；
  6. **Weight Decay 有效衰减尺度**：保持 $\eta \cdot \lambda \cdot \text{steps} \approx \text{const}$。
- **近似常数的超参**：纵横比 $d_{\text{model}}/L \in [32, 128]$、MLP 倍率（GELU `4×` / SwiGLU `8/3×`）、单头维度 $d_{\text{head}} \in \{64, 128\}$、AdamW $\beta_1=0.9, \beta_2=0.95$、`grad_clip=1.0`。

### 2.4 语料审计与 `s115` 实测硬件吞吐

我们从 `HuggingFaceFW/fineweb-edu (sample-10BT)` 切出前 3 个分片共 **2,163,675 篇**训练文档（**22.36 亿 tokens**，10.34 GB 原始 UTF-8 文本），严格隔离最后 16,000 篇（**1,603 万 tokens**）作验证集，并用 MD5 精确去重剔除了 **325 篇跨集重合文档**，实现严格 **0 泄漏**。

![FineWeb-Edu 语料质量分布与 s115 实测算力利用率](../figures/fig1_corpus_and_hardware.png)

可以看到，随着模型从 18M 放大到 127M（2×4090 DDP），单卡矩阵规模摆脱了内核启动瓶颈，有效算力利用率（MFU，以 RTX 4090 BF16 FP32 累加峰值 165.2 TF 为基准）从 `21%` 稳步爬升到 **`45%`（实测 150 TFLOPS / 178.6k tok/s）**，且单卡峰值显存始终压在 **8.6 GB** 以内。

---

## 3　亲手测出 Scaling Law 与固定算力 IsoFLOP 谷底

### 3.1 四档 Chinchilla Scaling Ladder（$R^2 = 0.9994$）

在完全相同的 FineWeb-Edu 零泄漏语料、GPT-2 词表（50,304 填充至 64 倍数）、现代架构（Pre-RMSNorm + RoPE + GQA + QK-Norm + SwiGLU）和 Muon+AdamW 优化器下，我们从 18M 一路训到 127M（算力跨度超过 **30 倍**），所有最终指标均在统一的 **105 万 token 高精度验证窗**、**全量 10,042 条 HellaSwag** 与 **2,376 条 ARC-Easy** 上测得：

| 模型档位 | 总参数量（非嵌入） | 训练 Tokens（倍数） | 总算力 $C = 6ND$ | 高精度 Val Loss | Val BPB | HellaSwag (10k) | ARC-Easy (2.4k) | 真实耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`18M Nano`** | 17.7M (4.8M) | 354M (`20.0N`) | $3.76 \times 10^{16}$ | 3.8639 | 1.2070 | 25.07% | 36.62% | 20.3 min |
| **`35M Micro`** | 35.3M (15.9M) | 705M (`20.0N`) | $1.49 \times 10^{17}$ | 3.5494 | 1.1087 | 26.55% | 40.11% | 54.6 min |
| **`61M Mini`** | 61.2M (35.4M) | 1,224M (`20.0N`) | $4.49 \times 10^{17}$ | 3.3283 | 1.0397 | 27.18% | 43.35% | 132.3 min |
| **`127M Flagship`** | 126.7M (88.1M) | 1,500M (`11.8N` / `17.0×非嵌`) | $1.14 \times 10^{18}$ | **3.1348** | **0.9792** | **29.27%** | **44.70%** *(峰值 45.37%)* | 140.0 min *(2×4090)* |

![FineWeb-Edu 实测 Chinchilla Scaling Law 幂律拟合](../figures/fig2_scaling_law_power_fit.png)

对这 4 个真实坐标点拟合经典幂律公式，得到了几乎完美贴合的直线：

$$L(C) = 1.20 + A \cdot C^{-0.093} \qquad (R^2 = \mathbf{0.9994})$$

顺着这条由我们自己显卡跑出的幂律直线外推：
- 若在 `s115` 4 张 4090 上花 **~20 小时**训一个 **500M**（10B tokens，$3 \times 10^{19}$ FLOPs）模型，FineWeb-Edu 验证 Loss 预计会降到 **`≈ 2.63`**（`≈ 0.82 BPB`）；
- 若花 **~3 天**训一个 **1B**（20B tokens，$1.2 \times 10^{20}$ FLOPs）模型，验证 Loss 预计可进一步压到 **`≈ 2.46`**（`≈ 0.77 BPB`）。

### 3.2 固定算力 IsoFLOP 权衡实验：一个反直觉的 U 型谷底

回到最实际的问题：**算力预算锁死在 $C \approx 1.49 \times 10^{17}$ FLOPs 时，到底该选小模型多喂数据，还是大模型少走步数？** 我们在完全相同的算力预算与余弦退火下跑了 4 种分配方案：

| IsoFLOP 配置 | 参数量（非嵌入） | 训练 Tokens | 总参倍数 / 非嵌倍数 | Val Loss | Val BPB | HellaSwag (10k) | ARC-Easy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`18M` 重度过训练** | 17.7M (4.8M) | 1,403M | `79.3N` / `291×` | 3.7504 | 1.1715 | 26.08% | 37.04% |
| **`35M` 经典 Chinchilla** | 35.3M (15.9M) | 705M | `20.0N` / `44.3×` | 3.5494 | 1.1087 | 26.55% | 40.11% |
| **`61M` 轻度欠训练（★ 实测最优）** | 61.2M (35.4M) | 406M | `6.6N` / **`11.5×`** | **3.4951** | **1.0918** | **26.70%** | **40.03%** |
| **`127M` 重度欠训练** | 126.7M (88.1M) | 196M | `1.5N` / `2.2×` | 3.5604 | 1.1122 | — | — |

![固定算力 IsoFLOP U 型谷底实证](../figures/fig6_isoflop_chinchilla_vs_overtrain.png)

**这个实验挖出了一个教科书里很少点破、但极其真实的细节**：按照“总参数 × 20”的死公式，谷底本该落在 `35M (20.0N)`，但真实 U 型谷底竟然向右偏移到了 **`61M (6.6N)`**，比 `35M` 还低了 `-0.054 nats`，而到了 `127M (1.5N)` 才拐头上翘！原因有两条，算完立刻豁然开朗：
1. **50k 大词表对小模型的参数挤压**：在 `18M` 和 `35M` 上，Embedding 层分别吃掉了 **73%** 和 **55%** 的总参数量！如果按真正干活的**非嵌入参数 $N_{\text{non-emb}}$** 算，`35M` 其实喂到了 `44.3×`（已经严重过训练），而 `61M` 的 `11.5×` 才更贴近真实平衡区；
2. **Muon 优化器的样本效率红利**：Muon 比 Chinchilla 论文当年的 AdamW 单位 token 学习效率高出约 1.5–1.8 倍，把最优的 $D/N$ 比例系统性地往更少 tokens、更大模型的方向拉了一截。

---

## 4　七年技术代差：2019 GPT-2 vs 2023 Llama vs 2026 Frontier

如果不换显卡、不换数据，光靠过去七年（2019 → 2026）大模型架构与优化器的演进，究竟能凭空“变”出多少倍算力？我们在完全对齐的 **~61M 参数、406M FineWeb-Edu tokens、同种子 `42`** 上做了三代同台对决：

| 时代配方 | 核心配置 | 参数量 | Val Loss | Val BPB | HellaSwag (10k) | ARC-Easy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2019 Classic GPT-2** | Pre-LN + 绝对位置编码 + GELU + AdamW (`1.2e-3`) | 61.0M | 3.6784 | 1.1490 | 25.93% | 38.72% |
| **2023 Modern Llama** | Pre-RMSNorm + RoPE + SwiGLU + GQA + AdamW (`1.2e-3`) | 61.2M | 3.5645 | 1.1134 | 26.02% | 39.10% |
| **2026 Frontier** | Modern + **QK-Norm** + **Muon (`0.02`)** + AdamW | 61.2M | **3.4951** | **1.0918** | **26.70%** | **40.03%** |

![2019 GPT-2 vs 2023 Modern Llama vs 2026 Frontier 同参数对比](../figures/fig3_era_showdown_2019_vs_2026.png)

结果极其清晰：**从 2019 换到 2023 现代架构，白捡 `-0.1139 nats`；再把优化器换成 2026 Muon，又白捡 `-0.0694 nats`（总计 `-0.1833 nats`），HellaSwag 与 ARC-Easy 同步单调胜出！** 更惊人的是横向看追平点：**2026 Frontier 仅训练到 `228.5M tokens` 就追平了 2019 GPT-2 跑完 `406M tokens` 的最终成绩——纯靠算法演进拿到了 `1.78×` 的等效算力加速！**
*(注：图 3 右栏墙钟图中，2026 曲线拉长到 60 分钟是因为该组跑在 GPU 0 期间短暂与其他用户进程共享算力降至 ~89k tok/s；在独占卡上 `scale_61m_mini` 实测吞吐为 `165k tok/s`，406M tokens 仅需 ~41 分钟，与 AdamW 的 37.5 分钟几乎持平。)*

### 4.1 打开引擎盖：为什么 Muon 比 AdamW 学得快这么多？

很多人只听说“Muon 用 5 步 Newton-Schulz 迭代给梯度做正交化”，但从未亲眼看过它到底把梯度矩阵改造成了什么样。我们直接从训完的 **`127M` 旗舰**里抽出中间层 `blocks.7.mlp.w_up`（形状 `2048 × 768`），在同一批真实 FineWeb-Edu 梯度上做了精确 SVD 奇异值分解：

![Muon vs AdamW 真实权重层奇异值谱解剖](../figures/fig4_muon_vs_adamw_svd_anatomy.png)

这张图堪称教科书级视觉暴击：
- **原始反向梯度 $G$**：前几个大奇异值像悬崖一样垄断了全部更新能量，768 维空间里的**有效秩（Effective Rank）只有 `36.6`**——超过 **95%** 的正交方向几乎没在学习！
- **AdamW 更新矩阵**：逐元素归一化把有效秩抬到了 **`110.1`**，但依然只利用了 **14.3%** 的矩阵维度；
- **Muon 更新矩阵（5 步 Newton-Schulz）**：把整条悬崖硬生生拉成一条贴近 `1.0` 的平坦高原，有效秩飙升至 **`727.7`（占满 768 维的 94.7%，是 AdamW 的 6.6 倍、原始梯度的 19.9 倍！）**。每一批相同的训练数据，Muon 都能把权重矩阵的几百个弱特征方向同时向前推进。

### 4.2 Break-It 极限压测：超高学习率下，QK-Norm 如何救回爆炸的注意力？

很多现代大模型（Gemma-2、Qwen3、nanochat）都在算 $QK^T$ 前多加了两行看似不起眼的 `Q = rms_norm(Q); K = rms_norm(K)`。它们到底有多救命？我们在 `61M` 模型上故意把 AdamW 学习率拧到危险的 **`lr = 6e-3`**（常规值的 5 倍），同时实时监测全网最大注意力 Logit（$\max QK^T / \sqrt{d_k}$）：

![超高学习率下 QK-Norm 稳定注意力 Logits 的 Break-It 实测](../figures/fig5_breakit_qknorm_stability.png)

- **无 QK-Norm**：全网最大注意力 Logit 在短短 60M tokens 内一路狂飙到 **`4,520.0`**！Softmax 彻底变成非 0 即 1 的死板尖峰，梯度范数剧烈抽搐（峰值 `3.11` 反复撞击裁剪线），最终 Val Loss 惨崩在 **`5.5985`**，HellaSwag 跌回随机猜测 **`25.20%`**；
- **开启 QK-Norm**：最大注意力 Logit 被死死锁在 **`21.0`**（缩小 **215 倍！**），梯度范数稳如直线（~`0.12`），验证 Loss 净救回 **`-1.429 nats`**（`4.1695`），ARC-Easy 从 `27.31%` 救回 `32.41%`。

---

## 5　外科手术“拆零件”实验室：逐个拆掉组块会发生什么？

为了彻底弄清现代 Transformer 里每一个模块的真实权重，我们在完全相同的 **`35M Micro` 骨架、`200M` FineWeb-Edu tokens、随机种子 `42`** 下，一口气做了 **10 组外科手术级对照**——每次只拆掉或替换 **1 个零件**：

| 实验组 | 手术改动 | 参数量 | Val Loss | $\Delta$ 相对基准 | Val BPB | ARC-Easy | 真实退化现象与机理 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`09 · Llama-3 文档掩码`** | **升级**：块对角掩码跨 `<EOS>` 隔离文档 | 35.3M | **3.7283** | **`-0.0189`** | **1.1646** | **37.29%** | **反超基准！** 彻底消除跨文章噪声干扰 |
| **`00 · 完整现代版`** | **Baseline**（Pre-RMSNorm + RoPE + 6 头 + QK-Norm + SwiGLU） | 35.3M | 3.7472 | `0.0000` | 1.1705 | 36.49% | 健康基线，语法流畅、具备基础科普续写 |
| **`08 · SwiGLU → ReLU`** | 拆掉门控，换成同参数 2 矩阵原版 ReLU | 35.3M | 3.7689 | `+0.0217` | 1.1773 | 35.40% | 轻微掉点，证明门控非线性确实有稳定红利 |
| **`07 · 6 头合 1 大头`** | 拆掉多头，`6×64d` 合并为 `1×384d`（同参！） | 35.3M | 3.7823 | `+0.0351` | 1.1815 | 35.82% | **同参同算力仍掉点**：单个 Softmax 无法同时盯住主语、时态和局部语法 |
| **`04 · 拆 RoPE (NoPE)`** | 彻底删掉位置编码 | 35.3M | 3.8485 | `+0.1013` | 1.2021 | 34.93% | **反直觉惊喜**：没有位置编码居然没变词袋！因果掩码本身隐式泄露了位置顺序 |
| **`03 · 改回 Post-Norm`** | 改回 2017 原版 $x=\text{Norm}(x+f(x))$ | 35.3M | 3.8876 | `+0.1404` | 1.2144 | 34.26% | 在现代大学习率下梯度穿不过 Norm，显著掉队 |
| **`05 · 拆全部 MLP`** | 删掉全部 FFN，只留 Attention 层 | 24.6M | 3.9634 | `+0.2162` | 1.2381 | 33.71% | 仍能做跨词路由与拷贝，但丧失了大半非线性知识记忆容量 |
| **`06 · 拆全部 Attention`** | 删掉全部自注意力，只留逐 token MLP | 29.9M | 5.7235 | **`+1.9763`** | 1.7878 | 28.58% | **彻底变瞎**：只能靠当前单个词猜下个词（神经 Bigram），生成全是局部 2 词短语拼接 |
| **`01 · 拆全部残差连接`** | 删掉所有 $x + f(x)$ 跳跃连接 | 35.3M | 7.6957 | **`+3.9485`** | 2.4039 | 27.19% | **梯度死亡**：9 层连乘信号彻底坍缩，退化成只会狂吐 `"the . of to in"` 的 Unigram 乱码机 |
| **`02 · 拆全部 RMSNorm`** | 删掉全部归一化层 | 35.2M | **NaN 爆炸** | **发散** | — | — | **2.7 分钟内直接数值上溢崩溃**，证明 Normalization 是现代深层网络生死线 |

![Transformer 外科手术拆零件实验室与按上下文位置 Loss 曲线](../figures/fig9_transformer_dissection_lab.png)

**重点看图 9 右栏（按序列位置 $t \in [0, 1023]$ 的逐位 Loss 曲线）**，它把每个零件的分工照得一清二楚：
- **拆残差（红点线）**与**拆 Attention（灰虚线）**是两条**完全水平的直线**——无论前面给它 10 个词还是 1,000 个词，Loss 纹丝不动，证明没有 Attention 就彻底失去了利用上下文的能力；
- **完整现代版（蓝实线）**随着上下文增长一路顺滑下降；而**拆 MLP 纯 Attention（橙线）**同样拥有随上下文下降的斜率（它依然会做信息路由！），只是整条曲线被整体抬高了一截（缺了存储世界知识的键值记忆库）。

### 5.1 实战细节验证：文章 2 真的会跨过 `<EOS>` 偷看文章 1 吗？

训练时把多篇文章塞进同一条 1024 序列并用 `<|endoftext|>` 隔开（GPT-2 做法）时，文章 2 究竟会不会偷看文章 1？我们设计了一个**跨文档偷看探针**：把一篇讲费曼量子电动力学的文章 A、`<|endoftext|>` 和一篇讲烤法棍面包的文章 B 拼在一起，直接测量文章 B 的注意力流向与输出分布偏移：

| 模型（掩码方式） | 单独喂文章 B（无 BOS） | `[<EOS> + 文章 B]` | `[无关文章 A + <EOS> + 文章 B]` | KL 偏移（`<EOS>+B` vs `A+<EOS>+B`） | 跨 `<EOS>` 偷看文章 A 注意力占比 | 倾倒在 `<EOS>` 上的 Sink 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`127M Flagship`（GPT-2 拼接）** | 3.3917 | 3.1923 | 3.0313 | **`1.029`** | **`25.07%`** | **`20.05%`** |
| **`35M Baseline`（GPT-2 拼接）** | 4.3588 | 4.1901 | 4.1005 | **`2.740`** | **`23.15%`** | **`15.46%`** |
| **`35M Doc-Mask`（Llama-3 掩码）** | **4.0881** | **4.0861** | **4.0893** | **`0.0064` (≈0)** | **`0.00%`** | **`0.00%`** |

**两个惊人实锤**：
1. **真的在偷看！** 哪怕有 `<|endoftext|>` 隔着，GPT-2 拼接模型里文章 B 仍有 **23%–25%** 的注意力重量直接漏进了风马牛不相及的量子力学文章里，并把另外 **15%–20%** 倒在 `<|endoftext|>` 上当“注意力垃圾桶（Attention Sink）”，造成输出分布剧烈漂移（KL 高达 `1.03 ~ 2.74`）；
2. **还会患上“无 BOS 戒断症”**：因为 GPT-2 拼接版平时习惯了文章前总有 `<|endoftext|>` 或前文当 Attention Sink，推理时如果直接单独输入文章 B（无 BOS），它的 Loss 会莫名恶化 `+0.27 ~ +0.36 nats`！而开启 **Llama-3 块对角文档掩码**后，三种输入下的 Loss 精确一致（`4.088 / 4.086 / 4.089`，KL 仅 `0.006`），彻底实现数学级隔离，连标准验证集和 ARC-Easy 都同时变强了！

*(顺带对应对话微调 SFT 的核心技巧：在把 `[用户问] ... [助手答] <EOS>` 送进模型时，不仅用文档掩码隔开不同样本，还会把用户提问所有位置的目标标签设为 `ignore_index = -100`，强制交叉熵只对助手回答及结尾停止符计算梯度——下面第 7 节的多位数加法实验正是严格采用这套掩码监督完成的。)*

---

## 6　训练数据配比、质量筛选与重复率实验室

同样是 `35M Micro` 模型、同样的 `200M` 训练 tokens，如果我们不动架构、不动超参，**只改喂给它的“伙食”**，会发生什么？我们在 FineWeb-Edu、真实 GitHub Python 代码（`codeparrot-clean`）、TinyStories 儿童故事三个完全独立的验证集 + 全量 HellaSwag / ARC-Easy 上做了五维交叉评测：

| 数据配方（均 200M tokens） | FineWeb-Edu Val | Python 代码 Val | TinyStories Val | HellaSwag (10k) | ARC-Easy | 核心发现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`100% FineWeb-Edu`（基准）** | **3.7472** | 3.268 | 3.357 | 25.41% | 36.49% | 通用基准最均衡，但几乎不会写代码 |
| **`100% Score≥4` 精选教科书** | 3.7869 *(+0.04)* | 3.313 | 3.476 | **25.78%** | **37.84% (+1.35%)** | **质量 > 分布贴合！** 虽然泛化网页 Loss 因分布偏移略升，但科学问答 **ARC-Easy 全场最高！** |
| **`70% Edu + 30% Python`** | 3.8459 *(+0.10)* | **1.308 (-1.96!)** | 3.402 | 25.48% | 35.02% | **超高性价比混配**：仅付 `+0.10 nats` 英文微税，就把代码能力从乱码级拉到能写缩进合法的 Python！ |
| **`50% Edu + 50% TinyStories`** | 3.9933 *(+0.25)* | 3.685 | **1.527** | **25.79%** | 34.34% (-2.15%) | **语料稀释效应**：叙事故事微涨 HellaSwag，但把科普推理 ARC-Easy 直接拉垮 `-2.15%` |
| **`100% Python 纯代码`** | 6.2899 *(+2.54)* | **1.152** | 5.828 | 28.64% *(2.5k)* | **25.72% (归零)** | 极端专才：能写带类型注解和 docstring 的 Python，但问它牛顿引力只吐出一个 `"the"` 就停机 |
| **`20M 数据重复 10 Epochs`** | **4.5056 (+0.76!)** | 4.933 | 3.879 | **25.29%** | **31.57% (-4.92%)** | **数据稀缺惨剧**：Train 狂跌到 `2.996`，Val 却在 Epoch 4 触底（`4.270`）后一路反弹回 `4.535`！ |

![数据配比跨领域泛化矩阵与 10-Epoch 重复背题过拟合拐点](../figures/fig10_data_mixture_and_repetition.png)

图 10 右栏非常直观地复现了 Muennighoff 等人（*Scaling Data-Constrained Language Models*）的核心结论：**在语言模型预训练里，同一批数据重复超过 3–4 轮后，验证集收益彻底见顶并开始倒退（记住了表面文本，却破坏了泛化能力）**——这恰恰把我们无缝带入了下一个最根本的问题。

---

## 7　什么是泛化？分布内（ID）与分布外（OOD）泛化的四重实证

很多时候我们把“泛化”当成一个模糊的好词，但结合实验，必须把它严格拆成三个完全不同的层次：

1. **死记硬背（Memorization）**：模型用庞大的参数量给训练集建了一张“查找表”。特征是 **Train Loss 极低，但任何没见过的测试样本都答不好**（就像上面 `20M × 10 Epochs` 后半段）。
2. **分布内泛化（In-Distribution / ID Generalization）**：测试样本虽然从未见过，但和训练样本来自**同一个分布** $P_{\text{test}} = P_{\text{train}}$（比如 FineWeb-Edu 训练集 → 零泄漏的 FineWeb-Edu 验证集，或 1–4 位数加法训练集 → 未见过的 1–4 位数测试题）。
3. **分布外泛化（Out-of-Distribution / OOD Generalization）**：测试样本来自**训练从未覆盖的分布** $P_{\text{test}} \neq P_{\text{train}}$——包括**领域偏移（Domain-OOD）**、**上下文长度外推（Length-OOD）**以及**组合规则外推（Compositional-OOD）**。

下面用 3 组干净利落的对照实验，把这三层边界一次看穿：

### 7.1 从“死记硬背”突然相变成“真泛化”：Grokking $(a+b)\bmod 97$ 实测

我们在模加法 $(a+b)\bmod 97$（共 $97^2 = 9,409$ 对样本）上随机只拿 **40%** 训练、**60%** 做未见过的 ID 测试集，对比开启权重衰减（`WD = 1.0`）与关闭权重衰减（`WD = 0.0`）：

- **前 100 步**：两组训练集准确率同时冲到 **`100.0%`**，但验证集双双卡死在 **`39.5%`**！（为什么不是 1%？一个有趣的数学细节：因为加法满足交换律 $a+b = b+a$，40% 训练对恰好覆盖了验证集里约 39.5% 的镜像对 $(b,a)$，模型立刻背会了对称性，然后彻底卡死！）
- **第 500 → 1,500 步（顿悟相变 Grokking！）**：在 **`WD = 1.0`** 组里，Weight Decay 持续挤压权重 L2 范数（$\lVert W\rVert_2$ 从 `29.77` 被硬生生压低到 **`21.75`**），逼迫模型放弃占内存的“查找表”，转而发现极简的**圆周傅里叶群算法**——于是验证集准确率在几百步内从 `39.9%` 垂直冲上 **`100.00%`**！
- **对照组 `WD = 0.0`**：没有权重压缩压力，模型心安理得地抱着死记表（$\lVert W\rVert_2$ 一路膨胀到 `44.67`），在 `40%` 平台足足僵死了 **3,500 步**。

### 7.2 残酷真相：ID 泛化拿 100%，不代表 OOD 能拿 1 分！

为了测试**组合长度 OOD**，我们训练了 3 组 4 层 Transformer 只做 **1–4 位数整数加法**（共 6.2 万道题，严格隔离测试集），然后同时测未见过的 **1–4 位数（ID）**与从未见过的 **5–6 位数（OOD）**：

| 加法表示与位置编码 | 1 位数 (ID) | 2 位数 (ID) | 3 位数 (ID) | 4 位数 (ID) | **5 位数 (OOD)** | **6 位数 (OOD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **标准正序 + RoPE** (`123+456=579`) | 43.3% | 92.5% | 97.8% | 98.8% | **`0.0%`** | **`0.0%`** |
| **进位倒序 + RoPE** (`123+456=975`) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **`0.0%`** | **`0.0%`** |
| **进位倒序 + NoPE**（无位置编码） | **100.0%** | **100.0%** | **100.0%** | **99.8%** | **`8.8%`** | **`0.2%`** |

![Grokking 记忆-泛化相变与多位数加法 ID 100% -> OOD 0% 断崖](../figures/fig11_generalization_grokking_and_ood.png)

看图 11 右栏的蓝色折线，那种视觉震撼过目难忘：**进位对齐倒序 + RoPE 在未见过的 1/2/3/4 位数上拿了四个完美的 `100.0%`（ID 泛化无可挑剔），但仅仅多出 1 位变成 5 位数，准确率立刻从 `100.0%` 垂直跌成 `0.0%`！**
因为它学到的算法强绑定在“训练见过的 RoPE 相对距离槽位”上；换成不依赖绝对相位槽的 **NoPE** 后，5 位数才开始冒出 `8.8%` 的外推萌芽。这给所有 AI 研究者敲响警钟：**高 ID 分数只能说明模型在“训练包络面内部”插值很好，绝不等于它真正学会了可无限外推的通用符号规则。**

### 7.3 真实语言模型的 4 倍长度外推 OOD（`T=1024 → T=4096`）

把同样的 OOD 视角搬回我们真正在 FineWeb-Edu 上训出的 **127M 旗舰**和 **35M 模型**（训练上下文严格都是 `T = 1024`），测试时强行喂给它们 **4 倍长度（`T = 4096`）** 的超长验证文本：

![真实语言模型 4 倍长度外推 OOD（默认 RoPE vs 零重训 NTK 频率缩放 vs NoPE）](../figures/fig12_length_ood_extrapolation.png)

这张图揭示了三个极其硬核的现代长上下文原理：
1. **2019 GPT-2 绝对位置编码**：越过 1024 索引直接越界报错，**外推能力严格为 0**；
2. **35M NoPE（无位置编码，紫点划线）**：虽然在 `0..1023` 内靠因果掩码学得不错（`3.80`），但一过 1024 边界立刻指数级崩塌（`2×` 跌到 `4.83`，`4×` 崩至 **`7.35`**）——因为因果掩码隐式学到的“长度标尺”完全无法外推；
3. **127M Flagship 默认 RoPE（$\theta = 10\text{k}$，红实线） vs 零重训 NTK 频率缩放（$\theta = 80\text{k}$，蓝实线）**：
   - 默认 RoPE 靠 QK-Norm 撑住了 2×（`3.07`），但进入 `2048..4095` 后开始明显爬坡恶化至 **`3.50`**（`+0.40 nats` OOD 衰减）；
   - **一行权重都不改、零成本重训**，仅在推理时把 RoPE 底频从 $\theta = 10\text{k}$ 拉大到 **$\theta = 80\text{k}$（NTK-Aware Scaling，把未见过的高频相位压回训练见过的角度区间内）**，蓝线在整整 **4 倍长度（`2048..4095`）上几乎彻底拉平（`3.256`）**，比默认 RoPE 凭空救回 **`-0.241 nats`**！

---

## 8　127M 旗舰通关复盘：击穿 1.00 BPB、能力涌现与大脑显微镜

最后回到我们在 `s115` 上用 **2× RTX 4090 DDP** 跑了 140 分钟、吃下 **15 亿 FineWeb-Edu tokens** 的旗舰模型 **`scale_127m_flagship`**（126.74M 总参数，与 OpenAI GPT-2 124M 参数体量对齐）：

![127M 旗舰模型全程训练动态与全量 HellaSwag / ARC-Easy 涌现轨迹](../figures/fig7_flagship_127m_emergence.png)

- **压缩率突破 1.00 bit/byte**：最终验证集 Loss **`3.1348`**（高精度 1M 窗），**`BPB = 0.9792 bits/byte`**——平均预测每 1 个原始英文字符所需信息量跌破 1 比特；
- **下游零样本涌现（纯 OOD 格式迁移，训练从未见过选择题！）**：
  - 全量 10,042 条 **HellaSwag** 从 150M 时的 `26.02%` 稳步一路攀升至 **`29.27%`**——**仅用 1.5B tokens（6.7× 更少的数据！）就几乎追平了训练 ~10B tokens 的 OpenAI GPT-2 124M 官方基线（`29.55%`）**；
  - 全量 2,376 条 **ARC-Easy 科学问答**从 `35.61%` 跃升至峰值 **`45.37%`**（最终 `44.70%`），显著超越同体量 GPT-2 124M 的常见零样本表现（~40–43%）。

### 8.1 打开 127M 大脑看注意力头分工

给训完的 127M 旗舰喂入一句真实的物理科普句（*"Newton discovered that gravity attracts every mass toward every other mass. Because gravity weakens with distance squared, planets orbit the Sun in ellipses."*），抽出早、中、晚 4 个注意力头的真实概率矩阵：

![127M 旗舰模型不同层注意力头真实分工热力图](../figures/fig8_attention_head_microscope.png)

肉眼即可看到现代 Transformer 内部自发涌现出的精密电路：
- **Attention Sink 竖条清晰可见**：第 0 个词（`New`）和句号（`.`）上出现了深蓝色的垂直高能带——这正是前面第 5.1 节跨文档探针定量测出的 **Attention Sink**，模型自发把不需要分配的 Softmax 冗余概率倾倒在句首和句界标点上；
- **浅层语法与局部路由（Layer 0 / Layer 2）**：强烈紧贴主对角线左侧（盯紧前 1–2 个词与从句引导词 `that` / `with`）；
- **深层全局语义聚合（Top Layer）**：注意力分布打开，跨句把第二句里的 `gravity`、`planets`、`orbit` 回连到第一句的 `Newton`、`attracts`、`mass`。

### 8.2 眼见为实：不同模型在真实提示词上的续写对比

固定完全相同的推理参数（`temp=0.65, top_p=0.9, seed=1234`），看不同规模、拆零件与数据配比模型在同一道物理题与 Python 代码题上的真实输出：

| 模型 | 物理提示词：`"In classical physics, Isaac Newton formulated the law of universal gravitation, which states that"` | Python 提示词：`"def fibonacci(n: int) -> list:\n    \"\"\"Return the first n Fibonacci numbers as a list.\"\"\"\n"` |
| :--- | :--- | :--- |
| **`拆残差 (35M)`** | `the the..s., are, this to in. in we of . of of., to the a in the...` *(完全退化成高频词 Unigram 乱码，两道题吐出几乎一模一样的词频碎片)* | `the the..s., are, this to in. in we of . of of., to the a in the...` |
| **`拆 Attention (35M)`** | `the far beyond the primary school, a better than the world. Pentralization of a variety of the most of the older. The most cases, and the body...` *(局部 2 词搭配合法，但毫无全局句意——纯神经 Bigram)* | `-the-minute video. - S. -related problems. The majority of the desired...` |
| **`18M Nano`** | `the relation of the same object, the same as the same, is equal to the same thing. The law of universal gravitation is the law of universal gravitation...` *(主题对上，但陷入严重循环复读)* | `"I had a great deal of a lot of knowledge in my mind," says Alan...` *(没见过代码，直接幻觉成小说对话)* |
| **`127M Flagship`** | `the gravitational force is a linear, non-linear force. Newton's law of gravity is also called the law of conservation of momentum. This law states that the force of gravity is equal to the force of attraction between two objects...` *(语法自然连贯，能准确调用“两物体间引力”等核心概念，小规模下仍有轻微物理概念混杂)* | *(纯 FineWeb-Edu 极少代码，直接输出 `<EOS>` 停止)* |
| **`70% Edu + 30% Code`** | `the sun would be at the center of the sun's magnetic field...` *(保有流畅科普英文)* | `    if n > 0:\n        n = n - n\n    if n > 0:...` *(已习得合法缩进与 `if` 语法块！)* |
| **`100% Python Code`** | `the` *(直接输出 `<EOS>` 停机——纯领域 OOD 瘫痪！)* | `    if n is None:\n        n = 0\n    else:\n        n = n ^ 1\n    return n\n\ndef _add_routine(func: str, n: int) -> str:` *(流畅生成带类型注解和 docstring 的完整函数定义！)* |

---

## 附录　把一步训练从头算到尾，以及全部 26 组实验总账本

### A.1 手算 `127M Flagship` 单步训练（`B=8, T=1024, grad_accum=8, 2×4090 DDP`）

1. **输入与目标张量**：每卡每次微批次读取 `x, y` 形状 `(8, 1024)`（`int64`），其中 `y[b, t] = x[b, t+1]`；经过 8 次梯度累积与 2 卡并行，单步 Global Batch = $8 \times 8 \times 2 \times 1024 = \mathbf{131,072\text{ tokens/step}}$；全量 1.50B tokens 共需 $1.50\times 10^9 / 131,072 = \mathbf{11,444\text{ steps}}$。
2. **逐层张量流经**：
   - `tok_emb(x)` → `(8, 1024, 768)`（BF16），参数 $50304 \times 768 = 38.63\text{M}$；
   - 进入 14 层 Block：Pre-RMSNorm → `Q: (8, 12, 1024, 64)`、`K, V: (8, 4, 1024, 64)`（3:1 GQA 省 3 倍 KV Cache）→ **QK-Norm** 归一化每头 64 维 → **RoPE** 旋转位置编码 → Flash SDPA 因果融合回 `(8, 1024, 768)` → 残差加回 → Pre-RMSNorm → **SwiGLU MLP** 升维至 `(8, 1024, 2048)` 再降回 `(8, 1024, 768)` → 残差加回；
   - Final RMSNorm → 权重共享 `lm_head` 投影至 `(8, 1024, 50304)` logits → 交叉熵 Loss（Step 0 实测 `10.992`，贴合理论随机值 $\ln(50304) = 10.826$）。
3. **单步精确计算量与实测 MFU**：
   - 每 token 线性层 $6 \times 126.74\text{M} = 7.604 \times 10^8$ FLOPs + 因果注意力 $6 \times 14 \times 768 \times 1024 = 6.606 \times 10^7$ FLOPs = **$8.265 \times 10^8$ FLOPs/tok**；
   - 2 卡实测稳态吞吐 **`184k tok/s`** → 有效算力 $1.84\times 10^5 \times 8.265\times 10^8 = \mathbf{152.1\text{ TFLOPS}}$；
   - 除以 2× RTX 4090 FP32 累加理论峰值 $2 \times 165.2 = 330.4$ TFLOPS → 真实 **MFU = `46.0%`**。

### A.2 全部 26 组预训练模型总账本

| 组别 | 实验名 | 参数量 | Tokens | Val Loss (1M 窗) | Val BPB | HellaSwag | ARC-Easy | 耗时 (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scaling** | `scale_18m_nano` | 17.7M | 354M | 3.8639 | 1.2070 | 25.07% *(10k)* | 36.62% | 20.3 |
| **Scaling** | `scale_35m_micro` | 35.3M | 705M | 3.5494 | 1.1087 | 26.55% *(10k)* | 40.11% | 54.6 |
| **Scaling** | `scale_61m_mini` | 61.2M | 1,224M | 3.3283 | 1.0397 | 27.18% *(10k)* | 43.35% | 132.3 |
| **Flagship** | `scale_127m_flagship` | 126.7M | 1,500M | **3.1348** | **0.9792** | **29.27%** *(10k)* | **44.70%** | 140.0 |
| **IsoFLOP** | `iso_18m_overtrain` | 17.7M | 1,403M | 3.7504 | 1.1715 | 26.08% *(10k)* | 37.04% | 71.0 |
| **IsoFLOP / Era** | `iso_61m_undertrain` *(2026 Frontier)* | 61.2M | 406M | 3.4951 | 1.0918 | 26.70% *(10k)* | 40.03% | 60.0 |
| **IsoFLOP** | `iso_127m_undertrain` | 126.7M | 196M | 3.5604* | 1.1122* | — | — | 35.1 |
| **Era Showdown** | `ablate_61m_gpt2_2019` | 61.0M | 406M | 3.6784 | 1.1490 | 25.93% *(10k)* | 38.72% | 35.3 |
| **Era Showdown** | `ablate_61m_modern_adamw` | 61.2M | 406M | 3.5645 | 1.1134 | 26.02% *(10k)* | 39.10% | 37.5 |
| **Break-It** | `break_61m_highlr_no_qknorm` | 61.2M | 120M | 5.5985 | 1.7488 | 25.20% *(2.5k)* | 27.31% | 11.3 |
| **Break-It** | `break_61m_highlr_with_qknorm` | 61.2M | 120M | 4.1695 | 1.3024 | 27.84% *(2.5k)* | 32.41% | 10.9 |
| **Dissect** | `dissect_09_doc_mask` | 35.3M | 200M | **3.7283** | **1.1646** | 25.60% *(10k)* | **37.29%** | 14.3 |
| **Dissect** | `dissect_00_baseline` | 35.3M | 200M | 3.7472 | 1.1705 | 25.41% *(10k)* | 36.49% | 15.8 |
| **Dissect** | `dissect_08_relu_mlp` | 35.3M | 200M | 3.7689 | 1.1773 | 30.96% *(2.5k)* | 35.40% | 12.1 |
| **Dissect** | `dissect_07_single_head` | 35.3M | 200M | 3.7823 | 1.1815 | 30.84% *(2.5k)* | 35.82% | 14.3 |
| **Dissect** | `dissect_04_no_rope` | 35.3M | 200M | 3.8485 | 1.2021 | 30.16% *(2.5k)* | 34.93% | 13.0 |
| **Dissect** | `dissect_03_post_norm` | 35.3M | 200M | 3.8876 | 1.2144 | 30.44% *(2.5k)* | 34.26% | 14.5 |
| **Dissect** | `dissect_05_no_mlp` | 24.6M | 200M | 3.9634 | 1.2381 | 30.40% *(2.5k)* | 33.71% | 9.4 |
| **Dissect** | `dissect_06_no_attn` | 29.9M | 200M | 5.7235 | 1.7878 | 25.92% *(2.5k)* | 28.58% | 8.9 |
| **Dissect** | `dissect_01_no_residual` | 35.3M | 200M | 7.6957 | 2.4039 | 24.72% *(2.5k)* | 27.19% | 14.5 |
| **Dissect** | `dissect_02_no_norm` | 35.2M | 200M | NaN 崩溃 | — | — | — | 2.7 |
| **Data Mix** | `mix_04_edu_hq4_only` | 35.3M | 200M | 3.7869 | 1.1829 | 25.78% *(10k)* | **37.84%** | 12.8 |
| **Data Mix** | `mix_01_edu70_code30` | 35.3M | 200M | 3.8459 | 1.2013 | 25.48% *(10k)* | 35.02% | 12.5 |
| **Data Mix** | `mix_03_edu50_stories50` | 35.3M | 200M | 3.9933 | 1.2474 | 25.79% *(10k)* | 34.34% | 12.6 |
| **Data Mix** | `mix_02_code100` | 35.3M | 200M | 6.2899 | 1.9648 | 28.64% *(2.5k)* | 25.72% | 12.6 |
| **Data Mix** | `mix_05_repeat_10epoch` | 35.3M | 200M | 4.5056 | 1.4074 | 25.29% *(10k)* | 31.57% | 12.8 |

*(注：标记 `(10k)` 为全量 10,042 条 HellaSwag，标记 `(2.5k)` 为前 2,500 条 ActivityNet 子集，两者不可跨口径直接相加减。)*

---

## 引用本文

如果这篇实验记录对你有帮助，可以这样引用：

```bibtex
@misc{sun2026fromscratchllm,
  title        = {从零手搓现代语言模型：在 4 张 RTX 4090 上实测 Scaling Law、拆零件实验室、数据配比与泛化边界},
  author       = {Sun, Feynman},
  year         = {2026},
  howpublished = {Blog post},
  url          = {https://blog.oppenheimer123.xyz/blog/from-scratch-llm/}
}
```
