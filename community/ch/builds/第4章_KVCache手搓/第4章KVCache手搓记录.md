# 第 4 章 KV Cache 手搓：生命周期、显存公式、分页与前缀复用（AMD / NVIDIA）

对着第 4 章把 KV Cache 从头写一遍，并且每一步都和“不用缓存、整段重算”的结果逐个对 logits：

1. **第 3 节的极简模型**：词表 10、4 维、单层单头、$W_Q=W_K=W_V=I$，把正文里的 $S$、$A$、$O$ 重算一遍，再把 Decode 那一步（正文没给数）算出来；
2. **一个能生成文本的小模型**（RoPE、GQA、RMSNorm、SwiGLU，随机权重），用三种方式生成同一段 token：
   - `recompute`：不用 KV Cache，每步整段重算；
   - `contiguous`：每个请求一段连续张量，Decode 时 `torch.cat` 追加，也就是第 5 节说的 naive 做法；
   - `paged`：全局 block 池 + 每个请求一张 block table + 引用计数，写满的块按前缀登记、后来的请求直接复用，长度不同的请求拼成一个 batch 做 Decode；
3. **第 4 节的公式**：Qwen3-4B-Thinking-2507 的例子逐个复算，第 6 节习题 3（Qwen2.5-1.5B）算出答案，再核对小模型里实际存下的字节数和公式一致；
4. **第 5 节的问题量化**：同一批请求在“按最大长度预留 / 连续精确分配 / 分页 / 分页 + 前缀共享”下各占多少显存，然后用 `paged` 引擎真跑一遍对账；
5. **测速**：有无 KV Cache 时 Decode 一步的耗时随上下文长度怎么变。

## 环境

| 项目 | AMD（本地） | NVIDIA（RunPod） |
|------|------|------|
| GPU | AMD Radeon 8060S（Strix Halo 核显，gfx1151），与 CPU 共享内存 | 见下文 NVIDIA 一节 |
| 驱动 / 运行时 | Linux 7.0.0-48 内核自带 amdgpu；ROCm 7.13（随 PyTorch nightly 打包，HIP 7.13.26162） | 同上 |
| PyTorch | 2.11.0+rocm7.13.0a20260426（`https://rocm.nightlies.amd.com/v2/gfx1151/`） | 同上 |
| Python | 3.14.7 | 同上 |
| SwanLab | 0.10.7 | 同上 |
| SGLang | 本记录不涉及 SGLang，只用 PyTorch | — |
| 代码 | 本目录 `kv_cache_ch4.py`、`test_kv_cache_ch4.py`、`run.sh` | 同一份代码 |

## 怎么跑

```bash
cd community/ch/builds/第4章_KVCache手搓

# 一键：自动建 .venv、装对应 PyTorch、跑单测和全部实验，结果在 results/ 下；有检查没过时退出码非 0
bash run.sh
# Strix Halo（gfx1151）官方 ROCm 轮子还不支持，换成 AMD 的 nightly 源：
TORCH_INDEX=https://rocm.nightlies.amd.com/v2/gfx1151/ bash run.sh
# 已经装好 PyTorch 的机器（RunPod 的 PyTorch 镜像）：
SKIP_INSTALL=1 bash run.sh

# 或者单独跑
python -m unittest -v test_kv_cache_ch4.py
python kv_cache_ch4.py toy      # 第 3 节手算
python kv_cache_ch4.py mem      # 第 4 节公式 + 习题 3
python kv_cache_ch4.py check    # 三种生成方式对 logits
python kv_cache_ch4.py sim      # 第 5 节：几种分配方式的显存账
python kv_cache_ch4.py bench    # 有无 KV Cache 的 Decode 耗时
```

AMD 的 ROCm 版 PyTorch 也是通过 `torch.cuda` 调用 GPU，所以代码里不区分厂商。

## 结果（本地 Radeon 8060S）

下面的数字来自 `OMP_NUM_THREADS=8 SKIP_INSTALL=1 PY=.venv/bin/python bash run.sh`：13 个单测全部通过，`[done] 全部通过`。

### 第 3 节：极简模型

```text
[toy] 正文 S/A/O 最大偏差 0.0e+00 / 4.6e-04 / 4.6e-04  OK
[toy] Decode a4=[0.243, 0.2318, 0.2656, 0.2595]  o4=[0.7214, 0.6859, 0.6171, 0.2656]  与整段重算差 0.0e+00，缓存 4 行
```

- 正文的 $S$、$A$、$O$ 都对得上，$A$ 和 $O$ 的 4.6e-4 是正文保留 3 位小数的舍入。
- 正文没给 Decode 那一步的数，这里补上：$q_4$ 对 4 个缓存位置的注意力权重约为 $[0.243, 0.232, 0.266, 0.260]$，比 Prefill 时的最后一行平均得多，因为 $x_4$ 和前三个 token 的点积都在 1 附近。
- 用缓存算一行，和把 4 个 token 整段重算取最后一行，差值是 0。

### 第 4 节：公式和习题 3

```text
[mem] Qwen3-4B 每 token 147456 B；T=100 Prefill 14,745,600 B = 14.06 MiB
[mem] 每多 1 token 0.141 MiB；T=100,l=1 14.20 MiB；T=100,l=200 42.19 MiB
[mem] 4K 0.56 GiB (0.60 GB)；32K 4.50 GiB (4.83 GB)；8×32K 36.0 GiB (38.7 GB)；权重 7.45 GiB (8.0 GB)
[mem] 单请求上下文到 54,253 token 时 KV 和权重一样大
[mem] 习题 3 Qwen2.5-1.5B：每 token 28672 B，Prefill(T=200) 5,734,400 B，Decode(l=100) 2,867,200 B，合计 8,601,600 B = 8.20 MiB
```

- 正文的数全部复现，但单位要注意：正文写的 MB、GB 实际是按 $2^{20}$、$2^{30}$ 算的（MiB、GiB）。按十进制，32K 上下文是 4.83 GB，8 个 32K 请求是 38.7 GB，权重是 8.0 GB。
- 习题 3：Qwen2.5-1.5B 的 `config.json` 里 $L=28$，`num_key_value_heads=2`，$d_h = 1536/12 = 128$，bf16。每 token $28\times2\times2\times128\times2 = 28{,}672$ B，只有 Qwen3-4B 的 1/5（KV 头少 4 倍、层少 8 层）。$T=200, l=100$ 合计 8,601,600 B ≈ 8.20 MiB。
- 对 Qwen3-4B，单个请求上下文到约 54K token 时 KV Cache 就和权重一样大。

### 三种生成方式对 logits

6 个请求，前 40 个 token 相同（模拟共用的 system prompt），后面 3 到 30 个随机 token，各生成 9 到 24 个 token。block 大小 16。fp32 和 bf16 各跑一次，结果相同：

```text
[check] contiguous_max_logit_err              0.000e+00  OK
[check] contiguous_tokens_equal                    True  OK
[check] contiguous_bytes_match_formula             True  OK
[check] paged_max_logit_err                   0.000e+00  OK
[check] paged_tokens_equal                         True  OK
[check] paged_noprefix_tokens_equal                True  OK
[check] paged_prefix_hit_tokens                     160  OK
[check] paged_prefill_computed/total            179/339  OK
[check] paged_peak_blocks (noprefix)            17 (27)  OK
[check] paged_leaked_blocks                           0  OK
[check] paged_noprefix_leaked_blocks                  0  OK
[check] contiguous_cat_copied_MiB                  5.81  OK
```

- 两种缓存和整段重算的 logits 在这块 GPU 上**逐位相同**（bf16 也是）：每个位置的输出只和它那一行的点积、softmax 有关，用不用缓存算的是同一组数。为了确认对数真的能发现错，单测里专门把一个 block 改坏，logits 立刻对不上。阈值留了余量（fp32 1e-4），换硬件有舍入差异也能过。
- `contiguous_bytes_match_formula`：每个请求缓存的字节数正好等于 $(T+l-1)\times L\times2\times n_{kv}\times d_h\times s$。是 $T+l-1$ 而不是 $T+l$：最后生成的那个 token 不会再被读，不用写进 KV。
- 前缀复用：后 5 个请求各命中 2 个整块（32 个 token），Prefill 实际只算了 339 个 token 里的 179 个；block 峰值从 27 降到 17。
- 请求全部结束、清掉前缀缓存后，block 全部回到空闲池，没有泄漏。
- naive 做法每步 `torch.cat` 都重新分配再拷贝：这么小的模型、这么短的序列，6 个请求就搬了 5.81 MiB。

### 第 5 节：几种分配方式各占多少

64 个请求，共用 512 token 的 system prompt，各自再加 16 到 256 个 token，输出 16 到 512 个 token，最大上下文 4096。按所有请求同时生成到最后一刻算：

```text
[sim] 64 个请求，实际需要 60,671 个 token 位置
[sim] reserve_max            262,144 token  是实际需要的 432.1%  按 Qwen3-4B 折合  36.00 GiB
[sim] contiguous_exact        60,671 token  是实际需要的 100.0%  按 Qwen3-4B 折合   8.33 GiB
[sim] paged                   60,992 token  是实际需要的 100.5%  按 Qwen3-4B 折合   8.38 GiB
[sim] paged_prefix_share      28,736 token  是实际需要的  47.4%  按 Qwen3-4B 折合   3.95 GiB
[sim] 块大小 -> 内部碎片  1:0.0%  8:0.3%  16:0.5%  32:1.4%  64:3.2%  128:6.8%  256:13.9%
[sim] Prefill 要算的 token 42,400，共享前缀后 10,144
[sim] paged 引擎实跑：各请求分到的块之和 = 1796（账面 1796），池峰值 1271，前缀命中 32,256 token（应为 32,256），实算 Prefill 10,144，泄漏 0，4.2s  OK
```

- 按最大长度预留，要的显存是实际的 4.3 倍。
- `contiguous_exact` 是不可能的理想情况：要提前知道每个请求会生成多长。分页不需要知道，只多 0.5%（每个请求最后一块没填满）。块越大，这部分浪费越多，256 时到 14%。
- 共享 system prompt 后只要实际的 47%，Prefill 计算量也从 42,400 降到 10,144 token。
- 引擎实跑的账和公式完全一致。池峰值 1271 比 1796 小，因为短请求先结束、块回池被长请求接着用了；上面的表按“同时生成到最后一刻”算，是最坏情况。

### 测速

$d_{model}=1024$、8 层、16 个 Q 头、4 个 KV 头，bf16，batch 1，测“已有 $T$ 个 token，再生成 1 个”要多久：

```text
[bench] bfloat16 ctx=  128  重算     8.47 ms  KV Cache   6.52 ms  快   1.3x  KV 1.0 MiB
[bench] bfloat16 ctx=  512  重算    21.64 ms  KV Cache   8.56 ms  快   2.5x  KV 4.0 MiB
[bench] bfloat16 ctx= 1024  重算    57.64 ms  KV Cache   7.33 ms  快   7.9x  KV 8.0 MiB
[bench] bfloat16 ctx= 2048  重算   174.80 ms  KV Cache   7.37 ms  快  23.7x  KV 16.0 MiB
```

重算的时间随上下文超线性增长（注意力是 $O(T^2)$，线性层是 $O(T)$）；用 KV Cache 时一步基本不变，因为 batch 1 时这么短的上下文里耗时主要是读权重。上下文越长，KV Cache 省得越多，代价是显存随上下文线性增长。

## 第 6.2 节测试题解答

下面 5 题按正文 6.2 节的顺序作答，能用代码验证的地方都对应上面 `kv_cache_ch4.py` 的输出。

### 1. Full Attention 推理中 KV Cache 来源于哪些计算，作用是什么？

每一层 Attention 里，对输入隐状态 $x_t$ 做三次线性投影：$q_t = x_t W_Q,\ k_t = x_t W_K,\ v_t = x_t W_V$（有 RoPE 时 $q_t, k_t$ 还要再乘位置旋转）。KV Cache 存的就是每一层、每个 KV 头算出来的 $k_t$ 和 $v_t$。

- **Prefill**：prompt 的 $T$ 个 token 一次性过模型，每层算出 $K_{1:T}, V_{1:T}$，做带因果 mask 的 $\mathrm{softmax}(QK^\top/\sqrt{d_h})V$，同时把 $K_{1:T}, V_{1:T}$ 整段写进 Cache。
- **Decode**：每步只输入上一步生成的 1 个 token，只算它自己的 $q_t, k_t, v_t$，把 $k_t, v_t$ 追加进 Cache，再用 $q_t$ 和 Cache 里的全部 $K_{1:t}$ 做点积、对 $V_{1:t}$ 加权求和。

作用：因果 mask 下，前面 token 的 $k, v$ 不会因为后面来了新 token 而改变，所以算一次就够了。缓存后，Decode 每步省掉了对历史 token 的 $W_K, W_V$ 投影（以及它们在之前所有层里的 MLP 等计算），单步计算量从对整段 $O(t)$ 个 token 做前向，降到只对 1 个 token 做前向。**仍然要算的**是新 token 的全部投影和 MLP，以及 $q_t$ 对全部 $t$ 个缓存位置的注意力（$O(t)$ 的读和点积），所以 Decode 是访存受限的。

实测：`[toy]` 里用缓存算 Decode 那一行和整段重算取最后一行差值为 0；`[check]` 里 `contiguous` 和 `paged` 两种缓存方式和 `recompute` 的 logits 最大误差约 6e-6（fp32），生成的 token 完全一致；`[bench]` 里 2048 上下文时用 KV Cache 一步快约 24 倍。

### 2. 一个请求从接收到生成结束，KV Cache 的完整生命周期

1. **分配**：请求进入调度后，按 prompt 长度 $T$ 给它分配存放 KV 的空间。naive 做法是一段连续张量（通常按最大长度预留）；分页做法是从全局 block 池里取 $\lceil T/B \rceil$ 个块，并建一张 block table。命中前缀缓存时，前面的整块直接引用已有的块（引用计数 +1），不用分配也不用算。
2. **Prefill 写入**：对未命中的 token 做一次前向，每层把 $K, V$ 写进分配好的位置。这时 Cache 里有 $T$ 个位置。Prefill 产生第一个输出 token。
3. **Decode 读取与追加**：每一步输入上一个 token，先把它的 $k, v$ 追加到 Cache（分页时当前块满了就再申请一个新块），再读全部缓存做 Attention，得到下一个 token。重复直到遇到 EOS 或达到 max_tokens。
4. **请求结束**：释放这个请求的 KV。naive 做法直接释放整段张量；分页做法把每个块的引用计数减 1，归零的块回到空闲池；如果开了前缀缓存，写满的块可以留在 radix 树里给后面的请求复用，等显存紧张时再按叶子优先淘汰（见“踩到的坑”第 2 条）。

注意最后生成的那个 token 没有再被输入模型，所以它的 KV 不会写入：结束时 Cache 里实际有 $T + l - 1$ 个位置。`[check]` 里 `paged_leaked_blocks = 0` 验证了所有请求结束后块全部归还。

### 3. 显存占用计算（Qwen2.5-1.5B，$T = 200$，$l = 100$）

Qwen2.5-1.5B 的 `config.json`：`num_hidden_layers` $L = 28$，`num_key_value_heads` $H_{kv} = 2$，`hidden_size / num_attention_heads` $= 1536/12$，所以 $d_h = 128$，bf16 每个数 2 字节。

$$\text{每 token} = 2\,(K, V) \times L \times H_{kv} \times d_h \times 2\,\text{B} = 2 \times 28 \times 2 \times 128 \times 2 = 28{,}672\ \text{B} = 28\ \text{KiB}$$

| 问题 | 计算 | 结果 |
|------|------|------|
| Prefill 结束时 | $200 \times 28{,}672$ | 5,734,400 B ≈ **5.47 MiB** |
| Decode 每生成 1 个 token 新增 | $1 \times 28{,}672$ | **28,672 B = 28 KiB** |
| 生成结束后总占用（按 $T+l$ 计） | $300 \times 28{,}672$ | 8,601,600 B ≈ **8.20 MiB** |
| （严格按实际写入的 $T+l-1$ 计） | $299 \times 28{,}672$ | 8,572,928 B ≈ 8.18 MiB |

`[mem]` 的输出和上表一致；`[check]` 里 `contiguous_bytes_match_formula = True` 也说明代码里实际存下的字节数和公式一致。

分析：

- **Prefill 是一次性的大头，Decode 是持续的线性增长。** 生成 100 个 token 又多出 Prefill 的 50%；生成越长，Decode 部分占比越高。
- **单个短请求的 KV 很小。** 8.2 MiB 相对 1.54B 参数 bf16 权重（约 2.87 GiB）只有约 0.3%。真正的压力来自**长上下文 × 并发**：单请求 32K 上下文就是 0.875 GiB；全部并发请求的 token 总数到约 10.7 万时，KV 就和权重一样大。
- **GQA 对 KV 显存影响很大。** Qwen2.5-1.5B 只有 2 个 KV 头，每 token 28 KiB；正文的 Qwen3-4B 每 token 144 KiB，是它的 5 倍多。
- 正文和本记录用的 MB/GB 都是 $2^{20}$/$2^{30}$（MiB/GiB），和显卡标称的十进制 GB 比较时要换算。

### 4. 多请求并发下，naive 连续分配会带来哪些问题

1. **预留浪费（内部碎片）**：请求开始时不知道最终长度，只能按 `max_tokens` 或最大上下文预留一整段连续空间，绝大部分请求用不满，预留部分别人也用不了。
2. **外部碎片**：请求长短不一、随时结束，释放后留下大小不一的空洞。总空闲显存够，却找不到一段足够大的连续区域给新请求，只能拒绝或排队。
3. **追加开销**：如果不预留、按需增长，连续张量满了就要重新分配更大的一段并把旧内容整体拷过去（`torch.cat` 每步都在做这件事），代价随长度增长。`[check]` 里 `contiguous_cat_copied_MiB = 5.81` 就是这 6 个短请求为追加额外拷贝的字节数。
4. **动态加入/退出不灵活**：continuous batching 需要请求随时进出 batch，连续布局下长度不同的请求难以拼成一个 batch，要么 padding 浪费计算和显存，要么重排拷贝。
5. **无法共享前缀**：多个请求有相同的 system prompt 时，每个请求各存一份相同的 KV，既重复占显存也重复算 Prefill。

本记录第 5 节对同一批请求做了对比：分页（block = 16）只在每个请求的最后一块有不到一块的浪费，峰值 27 块；再加前缀共享，峰值降到 17 块，Prefill 只算了 339 个 token 中的 179 个（`paged_prefix_hit_tokens = 160`）。这正是 PagedAttention 和 RadixAttention 要解决的问题。

### 5. 能否把部分或全部 KV Cache 放到 CPU 内存？收益与代价

可以，而且 SGLang 已经这样做了：[HiCache](https://www.lmsys.org/blog/2025-09-10-sglang-hicache) 把 RadixAttention 扩展成 HiRadixTree，GPU 显存、CPU 主机内存、外部存储（Mooncake、3FS、NIXL 等）组成多级缓存，HiRadixTree 像页表一样记录每段 KV 在哪一级。

**收益**

- **容量大得多**：主机内存通常是显存的数倍，能留住更多前缀，多轮对话、Agent、长文档问答这类前缀复用多的场景命中率明显提高。HiCache 博客里 Novita AI 的编码 Agent 场景命中率从 40% 升到 80%，平均 TTFT 降 56%、吞吐翻倍；作者自测最高 6 倍吞吐、TTFT 最多降 80%。
- **省 Prefill 计算**：从 CPU 搬回 KV 通常比在 GPU 上重算长前缀快，TTFT 下降。
- **缓解显存压力**：不活跃请求或冷前缀可以换出，GPU 上能放更大的 batch，减少因 OOM 被抢占重算。

**代价**

- **传输带宽和延迟**：CPU↔GPU 走 PCIe（或 NVLink-C2C），带宽比 HBM 低一个数量级以上。如果 **Decode 每步都要从 CPU 读全部 KV**，Attention 本来就是访存受限，速度会被 PCIe 拖垮，所以一般只把**当前不用**的 KV 放在 CPU，用之前搬回 GPU，而不是 GPU 直接跨 PCIe 计算。
- **需要重叠隐藏延迟**：HiCache 用逐层重叠，第 $N$ 层在算的时候加载第 $N+1$ 层的 KV；外部存储延迟更高、更不稳定，只能提前预取，还要在“等预取完成”和“到点就调度、剩下的重算”之间取舍（`--hicache-storage-prefetch-policy` 的 `wait_complete`、`timeout` 等）。
- **写回策略的权衡**：write-through 命中最好但占带宽；write-through-selective 只备份热点；write-back 在下级容量紧时减压。
- **工程复杂度**：多级一致性、淘汰策略、内存布局（GPU 侧 layer-first 方便计算，主机侧 page-first 方便 IO）、专用传输 kernel（博客称比 `cudaMemcpyAsync` 最高快 3 倍）、pinned memory 占用等。
- **对本机（Strix Halo）的特殊情况**：Radeon 8060S 是核显，和 CPU 共享同一块内存，“放到 CPU 内存”不会带来额外的物理容量，也没有 PCIe 搬运，收益和代价都和独立显卡不同。

结论：作为**容量扩展和前缀复用的第二级缓存**收益很大；作为 **Decode 时 Attention 直接读取的主存**代价太大。关键是把搬运和计算重叠起来，并用命中率衡量值不值得搬。

## NVIDIA

（待 RunPod 结果补上。）

## 踩到的坑

1. **正文的 MB、GB 其实是 MiB、GiB。** 公式和数都对，只是单位按 $2^{20}$、$2^{30}$ 算；换成十进制 GB，32K 上下文是 4.83 而不是 4.50。和显卡标称显存（十进制）比的时候要换算。
2. **前缀缓存不能先淘汰父块。** 第一版按“最久未用”淘汰，结果把前缀链中间的块删了，后面的块虽然还占着显存，却再也匹配不到。改成只淘汰叶子块（后面没有更长的已缓存前缀），删掉叶子后父块变成叶子再接着挑。单测 `test_prefix_match_full_blocks_only_and_evict` 抓到的。
3. **同一波到达的请求互相命中不了。** 一开始只在请求结束时登记前缀，所有请求一起 Prefill 时一个都命中不了。改成每个请求 Prefill 完就登记 prompt 的整块。
4. **命中整个 prompt 时也要留最后一个 token 去算。** 不然拿不到预测下一个 token 的 logits。所以命中的块数上限是 $\lfloor (T-1)/\text{block} \rfloor$。
5. **只复用写满的块。** 没写满的块后面还要接着写，不同请求接下去的内容不一样，不能共享。所以复用总是从一个新块开始写，不会写坏别人的 KV。
6. **最后生成的 token 不写 KV。** 显存账里请求结束时是 $T+l-1$ 个位置，不是 $T+l$。

## 参考资料

- [第 4 章 推理的核心数据结构入门](../../../../course-material/ch/part1/第4章_推理的核心数据结构入门.md)
- [Qwen3-4B-Thinking-2507 config.json](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/main/config.json)
- [Qwen2.5-1.5B config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json)
