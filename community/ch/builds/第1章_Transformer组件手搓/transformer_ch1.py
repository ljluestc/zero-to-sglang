#!/usr/bin/env python3
"""第 1 章 Transformer 四大组件手搓 + SwanLab 记录。

按第 1 章正文实现：
  4.1 正余弦位置编码      SinusoidalPositionalEncoding
  4.2 多头注意力          MultiHeadAttention（带因果掩码）
  4.3 层归一化与残差连接  LayerNorm / AddNorm（Post-Norm：LayerNorm(x + Sublayer(x))）
  4.4 前馈网络 + ReLU     FeedForward（512 -> 2048 -> 512）

三个子命令：
  check   把手搓组件和 PyTorch 自带实现逐个对数（权重拷贝过去，比最大绝对误差）
  bench   论文参数（d_model=512, h=8, d_ff=2048, N=6）下测前向吞吐
  train   用这些组件拼一个只有解码器的小模型，学“把数字序列倒过来”，
          可选去掉位置编码做对照（--no-pe），曲线记到 SwanLab

设备自动选择：NVIDIA（CUDA）和 AMD（ROCm）在 PyTorch 里都走 torch.cuda，没有 GPU 就用 CPU。

    python transformer_ch1.py check
    python transformer_ch1.py bench
    python transformer_ch1.py train --swanlab-mode local
    python transformer_ch1.py train --swanlab-mode local --no-pe
    python transformer_ch1.py all --swanlab-mode local      # 依次跑上面全部
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 4.1 正余弦位置编码
# ---------------------------------------------------------------------------


def sinusoidal_pe(max_len: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / base^(2i/d)), PE[pos, 2i+1] = cos(同一频率)。形状 [max_len, d_model]。"""
    if d_model % 2:
        raise ValueError("d_model 必须是偶数：每对 (2i, 2i+1) 共用一个频率")
    pos = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)  # [L, 1]
    two_i = torch.arange(0, d_model, 2, dtype=torch.float64)  # [d/2]，就是公式里的 2i
    angle = pos / torch.pow(base, two_i / d_model)  # [L, d/2]
    pe = torch.empty(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe.float()


class SinusoidalPositionalEncoding(nn.Module):
    """X = Token + PE(pos)。不含可训练参数，用 buffer 存。"""

    def __init__(self, d_model: int, max_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.register_buffer("pe", sinusoidal_pe(max_len, d_model, base), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L, d]
        return x + self.pe[: x.size(1)].to(x.dtype)


# ---------------------------------------------------------------------------
# 4.2 多头注意力
# ---------------------------------------------------------------------------


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """True 表示“不许看”：第 t 行只能看 0..t 列。"""
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.d_model, self.h, self.d_k = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.last_attn: torch.Tensor | None = None  # [B, h, L, L]，画图用

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        return x.reshape(b, l, self.h, self.d_k).transpose(1, 2)  # [B, h, L, d_k]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, keep_attn: bool = False):
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), self._split(self.w_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)  # [B, h, L, L]
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        if keep_attn:
            self.last_attn = attn.detach()
        out = attn @ v  # [B, h, L, d_k]
        out = out.transpose(1, 2).reshape(x.size(0), x.size(1), self.d_model)  # Concat
        return self.w_o(out)


# ---------------------------------------------------------------------------
# 4.3 层归一化与残差连接
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    """在最后一维上做 (x - mean) / sqrt(var + eps) * gamma + beta，方差用有偏估计（除以 d）。"""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta


class AddNorm(nn.Module):
    """output = LayerNorm(x + Dropout(Sublayer(x)))，即原论文的 Post-Norm。"""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.drop(sublayer_out))


# ---------------------------------------------------------------------------
# 4.4 前馈网络
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """Linear(d_model -> d_ff) -> ReLU -> Linear(d_ff -> d_model)；ReLU 只在第一层之后。"""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.relu(self.lin1(x)))


# ---------------------------------------------------------------------------
# 组装：一个 Transformer 块，和一个只有解码器的小语言模型
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.add_norm1 = AddNorm(d_model, dropout)
        self.ffn = FeedForward(d_model, d_ff)
        self.add_norm2 = AddNorm(d_model, dropout)

    def forward(self, x, mask=None, keep_attn: bool = False):
        x = self.add_norm1(x, self.attn(x, mask, keep_attn))
        return self.add_norm2(x, self.ffn(x))


class TinyDecoderLM(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, n_layers: int,
                 max_len: int = 512, use_pe: bool = True, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab, d_model)
        self.pe = SinusoidalPositionalEncoding(d_model, max_len) if use_pe else nn.Identity()
        self.blocks = nn.ModuleList(TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.lm_head = nn.Linear(d_model, vocab)

    def forward(self, ids: torch.Tensor, keep_attn: bool = False) -> torch.Tensor:
        x = self.pe(self.embed(ids) * math.sqrt(self.d_model))  # 论文 3.4：嵌入乘 sqrt(d_model)
        mask = causal_mask(ids.size(1), ids.device)
        for blk in self.blocks:
            x = blk(x, mask, keep_attn)
        return self.lm_head(x)  # [B, L, vocab]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def env_info(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "backend": "rocm" if torch.version.hip else ("cuda" if torch.version.cuda else "cpu"),
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gcn_arch"] = getattr(props, "gcnArchName", None)
        info["capability"] = f"{props.major}.{props.minor}"
        info["total_mem_gb"] = round(props.total_memory / 2**30, 1)
    return info


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def heatmap_uint8(t: torch.Tensor, scale: int = 4):
    """把二维张量线性拉伸到 0..255 再放大，直接交给 swanlab.Image，不依赖 matplotlib。"""
    import numpy as np

    a = t.detach().float().cpu().numpy()
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo + 1e-12) * 255.0
    a = np.kron(a, np.ones((scale, scale))).astype("uint8")
    return a


class Tracker:
    """SwanLab 的一层薄包装：mode=disabled 或没装 swanlab 时什么都不做。"""

    def __init__(self, mode: str, project: str, name: str, config: dict, logdir: str, tags: list[str],
                 description: str = ""):
        self.run = None
        self.sw = None
        self.no_media = False
        if mode == "disabled":
            return
        try:
            import swanlab
        except ImportError:
            print("[swanlab] 未安装，跳过记录（pip install swanlab）", file=sys.stderr)
            return
        self.sw = swanlab
        # 参数名和 Diy-LLM 的 SwanLab 介绍保持一致（experiment_name / logdir），0.10 里仍然有效
        self.run = swanlab.init(project=project, experiment_name=name, description=description or None,
                                config=config, mode=mode, logdir=logdir, tags=tags)

    def log(self, data: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.sw.log(data, step=step)

    def image(self, key: str, arr, caption: str, step: int | None = None) -> None:
        if self.run is None or self.no_media:
            return
        try:
            img = self.sw.Image(arr, caption=caption)
        except ImportError:  # swanlab.Image 依赖 Pillow，只装了 swanlab 本体时没有
            self.no_media = True
            print("[swanlab] 缺 Pillow，跳过图片记录（pip install 'swanlab[media]'）", file=sys.stderr)
            return
        self.sw.log({key: img}, step=step)

    def text(self, key: str, content: str, step: int | None = None) -> None:
        if self.run is not None:
            self.sw.log({key: self.sw.Text(content)}, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.sw.finish()


# ---------------------------------------------------------------------------
# check：和 PyTorch 自带实现对数
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_check(device: torch.device, d_model=512, n_heads=8, d_ff=2048, seq=32, batch=4, seed=0) -> dict:
    torch.manual_seed(seed)
    x = torch.randn(batch, seq, d_model, device=device)
    mask = causal_mask(seq, device)
    res = {}

    # PE：公式逐点核对 + 取值范围
    pe = sinusoidal_pe(seq, d_model)
    pos, i = 5, 3
    want_sin = math.sin(pos / 10000 ** (2 * i / d_model))
    want_cos = math.cos(pos / 10000 ** (2 * i / d_model))
    res["pe_formula_err"] = max(abs(pe[pos, 2 * i].item() - want_sin), abs(pe[pos, 2 * i + 1].item() - want_cos))
    res["pe_abs_max"] = pe.abs().max().item()

    # MHA vs nn.MultiheadAttention（拷权重）
    mine = MultiHeadAttention(d_model, n_heads).to(device)
    ref = nn.MultiheadAttention(d_model, n_heads, batch_first=True).to(device)
    ref.in_proj_weight.copy_(torch.cat([mine.w_q.weight, mine.w_k.weight, mine.w_v.weight]))
    ref.in_proj_bias.copy_(torch.cat([mine.w_q.bias, mine.w_k.bias, mine.w_v.bias]))
    ref.out_proj.weight.copy_(mine.w_o.weight)
    ref.out_proj.bias.copy_(mine.w_o.bias)
    ref.eval()
    res["mha_max_err"] = (mine(x, mask) - ref(x, x, x, attn_mask=mask, need_weights=False)[0]).abs().max().item()

    # LayerNorm vs nn.LayerNorm
    ln = LayerNorm(d_model).to(device)
    ln.gamma.copy_(torch.randn(d_model, device=device))
    ln.beta.copy_(torch.randn(d_model, device=device))
    ref_ln = nn.LayerNorm(d_model).to(device)
    ref_ln.weight.copy_(ln.gamma)
    ref_ln.bias.copy_(ln.beta)
    res["layernorm_max_err"] = (ln(x) - ref_ln(x)).abs().max().item()

    # 整个块 vs nn.TransformerEncoderLayer(norm_first=False, relu)，就是 Post-Norm 的原版结构
    blk = TransformerBlock(d_model, n_heads, d_ff).to(device).eval()
    ref_blk = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0, activation="relu",
                                         batch_first=True, norm_first=False).to(device).eval()
    a = blk.attn
    ref_blk.self_attn.in_proj_weight.copy_(torch.cat([a.w_q.weight, a.w_k.weight, a.w_v.weight]))
    ref_blk.self_attn.in_proj_bias.copy_(torch.cat([a.w_q.bias, a.w_k.bias, a.w_v.bias]))
    ref_blk.self_attn.out_proj.weight.copy_(a.w_o.weight)
    ref_blk.self_attn.out_proj.bias.copy_(a.w_o.bias)
    ref_blk.linear1.weight.copy_(blk.ffn.lin1.weight)
    ref_blk.linear1.bias.copy_(blk.ffn.lin1.bias)
    ref_blk.linear2.weight.copy_(blk.ffn.lin2.weight)
    ref_blk.linear2.bias.copy_(blk.ffn.lin2.bias)
    for mine_ln, theirs in ((blk.add_norm1.norm, ref_blk.norm1), (blk.add_norm2.norm, ref_blk.norm2)):
        theirs.weight.copy_(mine_ln.gamma)
        theirs.bias.copy_(mine_ln.beta)
    # 关掉快速路径，保证走的是和公式一致的普通实现
    prev = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        res["block_max_err"] = (blk(x, mask) - ref_blk(x, src_mask=mask)).abs().max().item()
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)

    # 因果性：改掉最后一个位置的输入，前面位置的输出必须一点不变
    x2 = x.clone()
    x2[:, -1] += 1.0
    res["causal_leak"] = (blk(x, mask)[:, :-1] - blk(x2, mask)[:, :-1]).abs().max().item()

    # 参数量：一个块 = 4*d^2+4d（注意力）+ 2*d*d_ff + d_ff + d（FFN）+ 4d（两个 LN）
    res["block_params"] = sum(p.numel() for p in blk.parameters())
    res["block_params_formula"] = 4 * d_model**2 + 4 * d_model + 2 * d_model * d_ff + d_ff + d_model + 4 * d_model
    return res


# ---------------------------------------------------------------------------
# bench：论文参数下的前向吞吐
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_bench(device: torch.device, d_model=512, n_heads=8, d_ff=2048, n_layers=6,
              batch=8, seq=256, iters=20, dtype=torch.float32) -> dict:
    torch.manual_seed(0)
    blocks = nn.ModuleList(TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)).to(device, dtype).eval()
    x = torch.randn(batch, seq, d_model, device=device, dtype=dtype)
    mask = causal_mask(seq, device)

    def fwd():
        h = x
        for b in blocks:
            h = b(h, mask)
        return h

    for _ in range(3):
        fwd()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fwd()
    sync(device)
    dt = (time.perf_counter() - t0) / iters
    # 矩阵乘 FLOPs：每层 QKVO 8*B*L*d^2，QK^T 和 AV 4*B*L^2*d，FFN 4*B*L*d*d_ff
    flops = n_layers * (8 * batch * seq * d_model**2 + 4 * batch * seq**2 * d_model + 4 * batch * seq * d_model * d_ff)
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "batch": batch, "seq": seq, "n_layers": n_layers,
        "ms_per_forward": dt * 1e3,
        "tokens_per_s": batch * seq / dt,
        "tflops": flops / dt / 1e12,
    }


# ---------------------------------------------------------------------------
# train：倒序任务
# ---------------------------------------------------------------------------

# 词表：0..9 是数字，10 是分隔符 SEP。样本 = 数字串 + SEP + 倒过来的数字串
SEP = 10
VOCAB = 11


def make_batch(batch: int, n_digits: int, gen: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
    src = torch.randint(0, 10, (batch, n_digits), generator=gen)
    seq = torch.cat([src, torch.full((batch, 1), SEP), src.flip(1)], dim=1)  # [B, 2n+1]
    inp, tgt = seq[:, :-1], seq[:, 1:].clone()
    tgt[:, : n_digits] = -100  # 只在 SEP 之后算损失：前半段是随机数字，本来就没法预测
    return inp.to(device), tgt.to(device)


@dataclass
class TrainConfig:
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_layers: int = 2
    n_digits: int = 8
    batch: int = 128
    steps: int = 2000
    warmup: int = 200
    lr_scale: float = 0.5  # 论文的 1.0 在这个小模型上末段震荡
    use_pe: bool = True
    seed: int = 0
    eval_every: int = 100


def noam_lr(step: int, d_model: int, warmup: int, scale: float) -> float:
    """论文 5.3 的学习率：d^-0.5 * min(step^-0.5, step * warmup^-1.5)。"""
    step = max(step, 1)
    return scale * d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)


@torch.no_grad()
def evaluate(model: TinyDecoderLM, cfg: TrainConfig, device, n: int = 1024) -> dict:
    model.eval()
    gen = torch.Generator().manual_seed(10_000 + cfg.seed)
    inp, tgt = make_batch(n, cfg.n_digits, gen, device)
    logits = model(inp)
    keep = tgt != -100
    pred = logits.argmax(-1)
    tok_acc = (pred[keep] == tgt[keep]).float().mean().item()
    seq_acc = ((pred == tgt) | ~keep).all(dim=1).float().mean().item()
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100).item()
    model.train()
    return {"eval/loss": loss, "eval/token_acc": tok_acc, "eval/seq_acc": seq_acc}


def run_train(device: torch.device, cfg: TrainConfig, tracker: Tracker | None = None, verbose: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = TinyDecoderLM(VOCAB, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_layers,
                          max_len=2 * cfg.n_digits + 1, use_pe=cfg.use_pe).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)  # 论文 5.3
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: noam_lr(s + 1, cfg.d_model, cfg.warmup, cfg.lr_scale))
    tracker = tracker or Tracker("disabled", "", "", {}, "", [])

    if cfg.use_pe:
        tracker.image("viz/positional_encoding", heatmap_uint8(sinusoidal_pe(64, cfg.d_model)),
                      "正余弦位置编码：行=位置 0..63，列=维度", step=0)

    history = []
    tokens = 0
    sync(device)
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        inp, tgt = make_batch(cfg.batch, cfg.n_digits, gen, device)
        loss = F.cross_entropy(model(inp).reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tokens += inp.numel()
        if step % 10 == 0 or step == 1:
            tracker.log({"train/loss": loss.item(), "train/lr": sched.get_last_lr()[0],
                         "train/grad_norm": gnorm.item()}, step=step)
        if step % cfg.eval_every == 0 or step == cfg.steps:
            sync(device)
            elapsed = time.perf_counter() - t0
            ev = evaluate(model, cfg, device)
            ev["perf/train_tokens_per_s"] = tokens / elapsed
            tracker.log(ev, step=step)
            history.append({"step": step, **ev})
            if verbose:
                print(f"step {step:5d}  loss {loss.item():.4f}  eval_tok_acc {ev['eval/token_acc']:.3f}  "
                      f"eval_seq_acc {ev['eval/seq_acc']:.3f}  {ev['perf/train_tokens_per_s']:.0f} tok/s")

    # 最后一层第 0 个头的注意力图：学会倒序后，SEP 之后的位置应当盯着对称位置（反对角线）
    inp, _ = make_batch(1, cfg.n_digits, torch.Generator().manual_seed(1), device)
    model.eval()
    with torch.no_grad():
        model(inp, keep_attn=True)
    attn = model.blocks[-1].attn.last_attn[0, 0]
    tracker.image("viz/attention_last_layer_head0", heatmap_uint8(attn, scale=16),
                  "最后一层 head0 注意力：行=query 位置，列=key 位置", step=cfg.steps)
    # 几条样例预测，记成文本，方便在面板里直接看模型输出
    samples, _ = make_batch(4, cfg.n_digits, torch.Generator().manual_seed(2), device)
    with torch.no_grad():
        pred = model(samples).argmax(-1)[:, cfg.n_digits:]
    lines = []
    for src, out in zip(samples[:, : cfg.n_digits].tolist(), pred.tolist()):
        want = src[::-1]
        lines.append(f"输入 {''.join(map(str, src))} | 期望 {''.join(map(str, want))} | "
                     f"输出 {''.join(map(str, out))} {'✓' if out == want else '✗'}")
    tracker.text("viz/samples", "\n".join(lines), step=cfg.steps)
    sync(device)
    return {"final": history[-1], "history": history, "wall_s": time.perf_counter() - t0,
            "params": sum(p.numel() for p in model.parameters()), "model": model}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "bench", "train", "all"])
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:1（AMD ROCm 也写 cuda）")
    ap.add_argument("--swanlab-mode", default="disabled", choices=["disabled", "local", "offline", "online"])
    ap.add_argument("--swanlab-project", default="zero-to-sglang-ch1")
    ap.add_argument("--logdir", default="./swanlog")
    ap.add_argument("--tag", action="append", default=[], help="附加到 SwanLab 实验的标签，可多次传")
    ap.add_argument("--steps", type=int, default=TrainConfig.steps)
    ap.add_argument("--lr-scale", type=float, default=TrainConfig.lr_scale)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pe", action="store_true", help="去掉位置编码做对照")
    ap.add_argument("--json", help="把结果写成 JSON 文件")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    env = env_info(device)
    print(json.dumps(env, ensure_ascii=False))
    tags = [env["backend"], env["device_name"]] + args.tag
    out: dict = {"env": env}
    ok = True

    if args.cmd in ("check", "all"):
        res = run_check(device)
        out["check"] = res
        tol = {"pe_formula_err": 1e-6, "mha_max_err": 1e-4, "layernorm_max_err": 1e-4,
               "block_max_err": 1e-4, "causal_leak": 0.0}
        for k, lim in tol.items():
            good = res[k] <= lim
            ok &= good
            print(f"[check] {k:20s} {res[k]:.3e}  (<= {lim:g})  {'OK' if good else 'FAIL'}")
        good = res["block_params"] == res["block_params_formula"] and res["pe_abs_max"] <= 1.0
        ok &= good
        print(f"[check] block_params         {res['block_params']} == {res['block_params_formula']}  "
              f"{'OK' if good else 'FAIL'}")

    if args.cmd in ("bench", "all"):
        dtypes = [torch.float32] + ([torch.bfloat16] if device.type == "cuda" else [])
        out["bench"] = []
        for dt in dtypes:
            r = run_bench(device, dtype=dt)
            out["bench"].append(r)
            print(f"[bench] {r['dtype']:9s} B={r['batch']} L={r['seq']} N={r['n_layers']}  "
                  f"{r['ms_per_forward']:.2f} ms  {r['tokens_per_s']:.0f} tok/s  {r['tflops']:.2f} TFLOP/s")

    if args.cmd in ("train", "all"):
        variants = [not args.no_pe] if args.cmd == "train" else [True, False]
        out["train"] = {}
        for use_pe in variants:
            cfg = TrainConfig(steps=args.steps, seed=args.seed, use_pe=use_pe, lr_scale=args.lr_scale)
            name = f"reverse-{'pe' if use_pe else 'nope'}-{env['backend']}-seed{args.seed}"
            desc = (f"第 1 章倒序任务，{'带' if use_pe else '去掉'}正余弦位置编码，"
                    f"{env['device_name']}（{env['backend']}）")
            tracker = Tracker(args.swanlab_mode, args.swanlab_project, name,
                              {**asdict(cfg), **{f"env/{k}": v for k, v in env.items()}},
                              args.logdir, tags + ["pe" if use_pe else "no-pe"], description=desc)
            if "bench" in out:
                for r in out["bench"]:
                    tracker.log({f"bench/{r['dtype']}_tokens_per_s": r["tokens_per_s"],
                                 f"bench/{r['dtype']}_tflops": r["tflops"]}, step=0)
            try:
                r = run_train(device, cfg, tracker)
            finally:
                tracker.finish()
            out["train"][name] = {k: r[k] for k in ("final", "wall_s", "params")}
            print(f"[train] {name}: {json.dumps(r['final'], ensure_ascii=False)}  {r['wall_s']:.1f}s")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
