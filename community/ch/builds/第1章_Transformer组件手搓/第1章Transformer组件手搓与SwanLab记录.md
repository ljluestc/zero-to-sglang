# 第 1 章 Transformer 四大组件手搓，并用 SwanLab 记录（AMD / NVIDIA）

对着第 1 章第 4 节，把正余弦位置编码、多头注意力、层归一化 + 残差、前馈网络各写一遍，然后做三件事：

1. **对数**：权重拷给 PyTorch 自带的 `nn.MultiheadAttention` / `nn.LayerNorm` / `nn.TransformerEncoderLayer`，比输出差多少；
2. **测速**：论文参数（$d_{model}=512, h=8, d_{ff}=2048, N=6$）下前向一次多久；
3. **训练**：用这些组件拼一个只有解码器的小模型，学“把 8 位数字倒过来写”，再把位置编码去掉做对照，看 4.1 节那句“自注意力本身不具备对输入顺序的感知能力”到底有多大影响。

曲线、图、样例输出都记到 [SwanLab](https://docs.swanlab.cn)。另外用 `verify_swanlab.py` 把下面这篇介绍里的用法逐条跑了一遍，用法参考 [Diy-LLM 的 SwanLab 使用介绍](https://datawhalechina.github.io/diy-llm/chapter1/swanlab%E4%BD%BF%E7%94%A8%E4%BB%8B%E7%BB%8D.html)。

## 环境

| 项目 | 值 |
|------|----|
| GPU | AMD Radeon 8060S（Strix Halo 核显，gfx1151），与 CPU 共享内存，PyTorch 看到 61.4 GB |
| 驱动 / 运行时 | Linux 7.0.0-44 内核自带 amdgpu；ROCm 7.13（随 PyTorch nightly 打包，HIP 7.13.26183） |
| PyTorch | 2.10.0+rocm7.13.0a20260513（`https://rocm.nightlies.amd.com/v2/gfx1151/`） |
| Python | 3.12.14 |
| SwanLab | 0.10.7 |
| SGLang | 本记录不涉及 SGLang，只用 PyTorch |
| 代码 | 本目录 `transformer_ch1.py`、`verify_swanlab.py`、`test_transformer_ch1.py`、`run.sh` |

## 怎么跑

### 本地

```bash
cd community/ch/builds/第1章_Transformer组件手搓

# 方式一：一键（自动建 .venv、装对应 PyTorch、跑单测和全部实验，结果在 results/ 下）
bash run.sh
# Strix Halo（gfx1151）官方 ROCm 轮子还不支持，换成 AMD 的 nightly 源：
TORCH_INDEX=https://rocm.nightlies.amd.com/v2/gfx1151/ bash run.sh

# 方式二：已经有装好 PyTorch 的环境
pip install 'swanlab[dashboard,media]'
python -m unittest -v test_transformer_ch1.py
python verify_swanlab.py                              # SwanLab 介绍里的用法逐条检查
python transformer_ch1.py check                       # 对数
python transformer_ch1.py bench                       # 测速
python transformer_ch1.py train --swanlab-mode local  # 训练，带位置编码
python transformer_ch1.py train --swanlab-mode local --no-pe   # 去掉位置编码
swanlab watch ./swanlog                               # 浏览器打开 http://127.0.0.1:5092
```

AMD 的 ROCm 版 PyTorch 也是通过 `torch.cuda` 调用 GPU，所以代码里不用区分厂商，`--device cuda` 在 AMD 上同样成立。

SwanLab 四种模式：`local` 需要 `swanlab[dashboard]`，用 `swanlab watch` 本地看；`offline` 只写文件，之后 `swanlab sync` 上传；`online` 要先 `swanlab login`；`disabled` 不记录。`run.sh` 默认用 `local`，不需要账号。

### SwanLab 用法逐条检查

`verify_swanlab.py` 按介绍页的写法（参数名照抄 `experiment_name`、`logdir`）跑一遍，每条都核对结果，而不只是“没报错”：

```text
swanlab 0.10.7
[swanlab] PASS init/log/media/reinit  2 个实验，媒体文件 ['.png', '.txt', '.wav']
[swanlab] PASS config(YAML)           config 读回 {'model': 'Qwen2.5-Math-1.5B', 'learning_rate': 2e-05, 'batch_size': 64}
[swanlab] PASS disabled               没有写任何 run 目录
[swanlab] PASS offline                写出 run-20261213_095312-2add79ru
[swanlab] PASS watch                  http://127.0.0.1:36307 列出 ['qwen-sft-v2', 'qwen-sft-v3']
[swanlab] SKIP sync                   SKIP（没设 SWANLAB_API_KEY）
```

| 检查 | 对应介绍页 | 怎么判定 |
|------|-----------|---------|
| init/log/media/reinit | `swanlab.init` 各参数、`swanlab.log` 带 step 和 `/` 分组、Image/Text/Audio、Jupyter 里 `finish` 后再 `init` | 两个实验都落盘，`media/` 下有 png、txt、wav |
| config(YAML) | config 可以传 YAML 文件路径 | 从 `run.config` 读回的值和文件一致 |
| disabled | `mode="disabled"` | 日志目录里没有 run |
| offline | `mode="offline"` | 写出一个 run，可以 `swanlab sync` |
| watch | `mode="local"` + `swanlab watch` | 起服务后请求它的 `/api/v1/project`，实验名和描述都对得上 |
| sync | `swanlab sync` | 设了 `SWANLAB_API_KEY` 才跑 |

### RunPod（AMD MI300X）

选 AMD 的 MI300X 机器，镜像用 RunPod 提供的 ROCm PyTorch 模板，PyTorch 已装好：

```bash
git clone -b community/ch1-build-amd https://github.com/<你的用户名>/zero-to-sglang.git
cd zero-to-sglang/community/ch/builds/第1章_Transformer组件手搓
pip install 'swanlab[dashboard,media]'
SKIP_INSTALL=1 RUN_TAG=runpod-mi300x bash run.sh
```

远程机器上看曲线，用 SSH 端口转发把 5092 拿回本地，再在机器上 `swanlab watch results/<目录>/swanlog`；或者 `swanlab login` 后 `swanlab sync results/<目录>/swanlog/run-*` 传到云端。

## 结果（本地 Radeon 8060S）

下面的数字来自 `OMP_NUM_THREADS=8 SKIP_INSTALL=1 PY=<ROCm 环境的 python> bash run.sh`，完整日志在 `results/` 下（没有提交）：16 个单测全部通过，SwanLab 检查 5 项通过、1 项（sync）跳过。

### 对数

```text
[check] pe_formula_err       1.009e-08  (<= 1e-06)  OK
[check] mha_max_err          8.345e-07  (<= 0.0001)  OK
[check] layernorm_max_err    1.907e-06  (<= 0.0001)  OK
[check] block_max_err        1.192e-06  (<= 0.0001)  OK
[check] causal_leak          0.000e+00  (<= 0)  OK
[check] block_params         3152384 == 3152384  OK
```

- 手搓的多头注意力、LayerNorm、整个 Post-Norm 块和 PyTorch 自带实现的最大绝对误差都在 1e-6 量级，是 FP32 舍入的水平；CPU 上同样通过。
- `causal_leak`：只改最后一个位置的输入，前面所有位置的输出一点都不变，说明因果掩码没有漏。
- 一个块的参数量 3,152,384，和手算 $4d^2+4d + 2d\,d_{ff}+d_{ff}+d + 4d$ 完全一致：注意力 1,050,624，FFN 2,099,712，两个 LayerNorm 2,048。FFN 占了三分之二。

### 测速

$B=8, L=256$，6 层，只做前向：

```text
[bench] float32   B=8 L=256 N=6  27.07 ms  75642 tok/s  3.09 TFLOP/s     # 第一次
[bench] bfloat16  B=8 L=256 N=6  10.79 ms  189797 tok/s  7.76 TFLOP/s
[bench] float32   B=8 L=256 N=6  50.72 ms  40378 tok/s  1.65 TFLOP/s     # run.sh 那次
[bench] bfloat16  B=8 L=256 N=6  12.19 ms  167954 tok/s  6.87 TFLOP/s
```

BF16 比 FP32 快 2.5 到 4 倍。测的时候机器上还跑着别的服务（负载均值在 50 左右），两次 FP32 差了将近一倍，数字只当量级参考。

### 训练：位置编码去掉会怎样

小模型：$d_{model}=128, h=4, d_{ff}=512$，2 层，Adam($\beta_1=0.9, \beta_2=0.98$) 加论文 5.3 节的 warmup 学习率（warmup 200 步，系数 0.5），batch 128，2000 步。任务是输入 8 位随机数字、一个分隔符，模型接着把这 8 位倒着写出来，只在分隔符之后算损失。评测用 1024 条没见过的样本；`seq_acc` 是 8 位全对的比例。

| seed | 有 PE：token 准确率 | 有 PE：整串全对 | 无 PE：token 准确率 | 无 PE：整串全对 |
|------|------|------|------|------|
| 0 | 0.999 | 0.994 | 0.808 | 0.172 |
| 1 | 0.999 | 0.992 | 0.790 | 0.140 |
| 2 | 0.994 | 0.949 | 0.843 | 0.217 |

每组训练在这块核显上 14 到 50 秒（同样受机器负载影响）。

同一个 seed 两次跑的结果不完全一样：第一次单独跑 `train` 时，有 PE 的三个 seed 整串全对是 0.968 / 0.952 / 0.996。GPU 上反向传播的一些归约用原子加，顺序不固定，误差在训练里被放大。所以只看三个 seed 的范围：有 PE 在 0.95 到 0.99，无 PE 在 0.14 到 0.22，两组之间的差距远大于组内波动。

<img src="./images/1-attention-pe-vs-nope.png" alt="有无位置编码时最后一层注意力对比" width="800">

左边有位置编码：分隔符 `|` 之后，每个输出位置的注意力集中在它的“镜像”输入位置上，形成一条反对角线。右边没有位置编码：注意力糊成一片，模型分不清该抄哪一位。

无 PE 时 token 准确率仍有 0.78 左右，而不是瞎猜的 0.1。原因是因果掩码本身泄露了一点位置信息：第 $t$ 个位置只能看到前 $t$ 个 token，靠“能看到多少个”可以大致推出自己在哪，但精度不够，整串全对的比例只有 15% 左右。

<img src="./images/1-pe-heatmap.png" alt="正余弦位置编码热力图" width="800">

位置编码本身：左边的低维频率高，相邻位置差别大；越往右频率越低，变化越慢。和 4.1 节说的“低维度对应高频，高维度对应低频”一致。单测里还验证了 4.1 节的另一条性质：$PE(pos+k)$ 等于 $PE(pos)$ 在每对 $(2i, 2i+1)$ 维度上旋转一个只和 $k$ 有关的角度。

## NVIDIA（RunPod RTX 3070）

同一个分支，在 RunPod 社区云上开一台 RTX 3070 8 GB（镜像 `runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`，自带 PyTorch 2.8.0+cu129、Python 3.12.3，驱动 595.99.02）：

```bash
git clone --depth 1 -b community/ch1-build-amd https://github.com/ljluestc/zero-to-sglang.git
cd zero-to-sglang/community/ch/builds/第1章_Transformer组件手搓
pip install 'swanlab[dashboard,media]' numpy
OMP_NUM_THREADS=8 SKIP_INSTALL=1 RUN_TAG=runpod-rtx3070 bash run.sh
```

16 个单测全部通过，SwanLab 检查 5 项通过、1 项（sync）跳过，退出码 0，整个 run.sh 约 5 分钟。

### 对数

```text
[check] pe_formula_err       1.009e-08  (<= 1e-06)  OK
[check] mha_max_err          3.576e-07  (<= 0.0001)  OK
[check] layernorm_max_err    1.431e-06  (<= 0.0001)  OK
[check] block_max_err        9.537e-07  (<= 0.0001)  OK
[check] causal_leak          0.000e+00  (<= 0)  OK
[check] block_params         3152384 == 3152384  OK
```

### 测速

```text
[bench] float32   B=8 L=256 N=6  13.24 ms  154651 tok/s  6.32 TFLOP/s
[bench] bfloat16  B=8 L=256 N=6  5.24 ms  390825 tok/s  15.98 TFLOP/s
```

### 训练

| seed | 有 PE：token 准确率 | 有 PE：整串全对 | 无 PE：token 准确率 | 无 PE：整串全对 |
|------|------|------|------|------|
| 0 | 0.998 | 0.980 | 0.811 | 0.171 |
| 1 | 0.999 | 0.990 | 0.809 | 0.170 |
| 2 | 0.998 | 0.987 | 0.810 | 0.167 |

每组约 30 秒。结论和 AMD 一致：有 PE 整串全对 0.98 到 0.99，无 PE 约 0.17。同一个 seed 在两块卡上的数字不完全一样，算子的累加顺序不同，训练会把差异放大。

## 踩到的坑

1. **SwanLab `local` 模式要装 dashboard。** 只 `pip install swanlab` 时，`mode="local"` 会报 `ImportError: Please install swanboard to use 'local' mode`，数据照样写下来，但 `swanlab watch` 用不了。装 `swanlab[dashboard]`；或者改用 `offline`，但那样只能 `swanlab sync` 上传后看（见第 4 条）。
2. **论文的学习率在小模型上末段震荡。** 直接用论文公式（系数 1.0）时，$d_{model}=128$ 的峰值学习率约 0.0063，1500 步时 `seq_acc` 在 0.88 到 0.97 之间来回跳；系数降到 0.5 并训练 2000 步后稳定。
3. **和 `nn.TransformerEncoderLayer` 对数要关快速路径。** 推理模式下它会走融合实现，ROCm 上还会提示 “Mem Efficient attention on Current AMD GPU is still experimental”。代码里用 `torch.backends.mha.set_fastpath_enabled(False)` 关掉再比。
4. **`offline` 模式的日志 `swanlab watch` 看不了。** 用 `offline` 写的目录，`swanlab watch` 能起服务，但接口报 `Get list experiments failed: Cannot use uninitialized Proxy`；同样，没装 dashboard 时用 `local` 写的目录也是这样。要本地看就装 `swanlab[dashboard]` 再用 `local`；`offline` 的日志只能 `swanlab sync` 上传后看。
5. **`description` 不能传空字符串。** `swanlab.init(description="")` 会报 pydantic 的 `ValidationError`，没有描述时传 `None` 或者不传。
6. **记图片、音频要装 `swanlab[media]`。** `swanlab.Image` 依赖 Pillow，只装 `swanlab` 本体时会报 `The 'PIL' feature requires additional dependencies`。`swanlab.Audio` 同理依赖 soundfile。本地因为装了 matplotlib 顺带有 Pillow 没发现，在干净的 CI 环境里才暴露。现在缺 Pillow 时只跳过图片、照常记标量。
7. **CPU 线程打架。** 机器负载高时，ROCm 版 PyTorch 在 CPU 上跑单测很慢（14 个用例 300 多秒）；设 `OMP_NUM_THREADS=8` 后，CPU 版 PyTorch 2.4 秒跑完。

## 参考资料

- [第 1 章 LLM 入门](../../../../course-material/ch/part1/第1章_LLM入门.md)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：位置编码公式（3.5 节）、嵌入乘 $\sqrt{d_{model}}$（3.4 节）、学习率（5.3 节）
- [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [Diy-LLM：SwanLab 使用介绍](https://datawhalechina.github.io/diy-llm/chapter1/swanlab%E4%BD%BF%E7%94%A8%E4%BB%8B%E7%BB%8D.html)
- [SwanLab 文档](https://docs.swanlab.cn)
