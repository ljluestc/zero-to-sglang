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
