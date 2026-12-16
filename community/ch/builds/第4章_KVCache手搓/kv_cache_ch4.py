#!/usr/bin/env python3
"""第 4 章 KV Cache 手搓：生命周期、显存公式、分页与前缀复用。

按第 4 章正文逐节动手：
  toy    第 3 节的极简模型（词表 10、4 维、单层单头、W_Q=W_K=W_V=I），把 S、A、O 和 Decode 一步重新算一遍
  check  一个带 RoPE、GQA、RMSNorm、SwiGLU 的小模型，三种算法生成同一段文本，逐步对 logits：
           recompute   不用 KV Cache，每步把整段序列重算一遍
           contiguous  每个请求一段连续张量，Decode 时 torch.cat 追加（第 5 节说的 naive 做法）
           paged       全局 block 池 + 每个请求一张 block table，引用计数，前缀按块复用，变长请求拼一个 batch 做 Decode
         同时核对：实际存下的 KV 字节数和第 4 节公式一致；请求结束后 block 全部还回空闲池
  mem    第 4 节的估算公式：Qwen3-4B-Thinking-2507 的例子逐个复算，第 6 节习题 3（Qwen2.5-1.5B）算出来
  sim    第 5 节的问题量化：同一批请求在「按最大长度预留 / 连续精确分配 / 分页 / 分页+前缀共享」下各占多少，
         再用 paged 引擎真跑一遍，看 block 池的峰值和账面一致
  bench  有无 KV Cache 的 Decode 单步耗时随上下文长度的变化

设备自动选择：NVIDIA（CUDA）和 AMD（ROCm）在 PyTorch 里都走 torch.cuda，没有 GPU 就用 CPU。

    python kv_cache_ch4.py toy
    python kv_cache_ch4.py check
    python kv_cache_ch4.py mem
    python kv_cache_ch4.py sim
    python kv_cache_ch4.py bench
    python kv_cache_ch4.py all --swanlab-mode local --json result.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

MiB = 1024**2
GiB = 1024**3

# ---------------------------------------------------------------------------
# 第 3 节：极简模型手算
# ---------------------------------------------------------------------------

# 正文给出的数（保留 3 位小数）
TOY_X = [[1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 1]]  # “I love AI”
TOY_S = [[1, None, None], [0.5, 1, None], [0.5, 0.5, 1.5]]  # None 表示 -inf
TOY_A = [[1, 0, 0], [0.378, 0.622, 0], [0.212, 0.212, 0.576]]
TOY_O = [[1, 0, 1, 0], [0.378, 0.622, 1, 0], [0.788, 0.788, 0.424, 0.576]]
TOY_X4 = [0.82, 0.726, 0.548, 0]  # embedding(“very”)


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """单头、因果掩码。q/k/v: [T, d]。返回 (S, A, O)。"""
    t, d = q.shape
    s = q @ k.T / math.sqrt(d)
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    s = s.masked_fill(mask, float("-inf"))
    a = torch.softmax(s, -1)
    return s, a, a @ v


@torch.no_grad()
def run_toy() -> dict:
    x = torch.tensor(TOY_X, dtype=torch.float64)
    w = torch.eye(4, dtype=torch.float64)  # W_Q = W_K = W_V = I
    q, k, v = x @ w, x @ w, x @ w
    kv_cache = {"K": k.clone(), "V": v.clone()}  # Prefill：K、V 写进缓存，Q 不存
    s, a, o = causal_attention(q, k, v)

    def err(mat, ref):
        e = 0.0
        for i, row in enumerate(ref):
            for j, val in enumerate(row):
                if val is None:
                    if mat[i, j].item() != float("-inf"):
                        return float("inf")
                else:
                    e = max(e, abs(mat[i, j].item() - val))
        return e

    # Decode：“very” 的向量投影出 q4/k4/v4，k4、v4 追加进缓存，q4 一行去读全部历史
    x4 = torch.tensor([TOY_X4], dtype=torch.float64)
    q4, k4, v4 = x4 @ w, x4 @ w, x4 @ w
    kv_cache["K"] = torch.cat([kv_cache["K"], k4])
    kv_cache["V"] = torch.cat([kv_cache["V"], v4])
    a4 = torch.softmax(q4 @ kv_cache["K"].T / math.sqrt(4), -1)
    o4 = a4 @ kv_cache["V"]
    # 对照：不用缓存，把 4 个 token 整段重算，取最后一行
    x_all = torch.cat([x, x4])
    _, a_full, o_full = causal_attention(x_all @ w, x_all @ w, x_all @ w)
    return {
        "S_err": err(s, TOY_S),
        "A_err": err(a, TOY_A),
        "O_err": err(o, TOY_O),
        "a4": [round(t, 4) for t in a4[0].tolist()],
        "o4": [round(t, 4) for t in o4[0].tolist()],
        "decode_vs_recompute_err": max((a4[0] - a_full[3]).abs().max().item(), (o4[0] - o_full[3]).abs().max().item()),
        "cache_rows": kv_cache["K"].shape[0],
    }


# ---------------------------------------------------------------------------
# 第 4 节：显存公式
# ---------------------------------------------------------------------------


def kv_bytes(tokens: int, n_layers: int, n_kv: int, head_dim: int, dtype_bytes: int, batch: int = 1) -> int:
    """KV_bytes = B × tokens × L × 2 × n_kv × d_h × s。2 是 K 和 V 各一份。"""
    return batch * tokens * n_layers * 2 * n_kv * head_dim * dtype_bytes


# 只抄算 KV 需要的字段，来源见 Hugging Face 上各模型的 config.json
MODEL_CONFIGS = {
    "Qwen3-4B-Thinking-2507": dict(n_layers=36, n_kv=8, head_dim=128, dtype_bytes=2, params=4.0e9),
    "Qwen2.5-1.5B": dict(n_layers=28, n_kv=2, head_dim=128, dtype_bytes=2, params=1.54e9),
}


def run_mem() -> dict:
    q3 = MODEL_CONFIGS["Qwen3-4B-Thinking-2507"]
    kw = {k: q3[k] for k in ("n_layers", "n_kv", "head_dim", "dtype_bytes")}
    per_tok = kv_bytes(1, **kw)
    rows = {
        "per_token_B": per_tok,
        "prefill_T100_B": kv_bytes(100, **kw),
        "prefill_T100_MiB": kv_bytes(100, **kw) / MiB,
        "new_token_MiB": per_tok / MiB,
        "T100_l1_MiB": kv_bytes(101, **kw) / MiB,
        "T100_l200_MiB": kv_bytes(300, **kw) / MiB,
        "ctx4k_GiB": kv_bytes(4096, **kw) / GiB,
        "ctx4k_GB": kv_bytes(4096, **kw) / 1e9,
        "ctx32k_GiB": kv_bytes(32768, **kw) / GiB,
        "ctx32k_GB": kv_bytes(32768, **kw) / 1e9,
        "8x32k_GiB": kv_bytes(32768, batch=8, **kw) / GiB,
        "8x32k_GB": kv_bytes(32768, batch=8, **kw) / 1e9,
        "weights_GiB": q3["params"] * 2 / GiB,
        "weights_GB": q3["params"] * 2 / 1e9,
    }
    # 上下文多长时 KV 追上权重
    rows["kv_equals_weights_at_tokens"] = int(q3["params"] * 2 // per_tok)
    q25 = MODEL_CONFIGS["Qwen2.5-1.5B"]
    kw25 = {k: q25[k] for k in ("n_layers", "n_kv", "head_dim", "dtype_bytes")}
    rows["ex3_qwen25_1p5b"] = {
        "per_token_B": kv_bytes(1, **kw25),
        "prefill_T200_B": kv_bytes(200, **kw25),
        "decode_l100_B": kv_bytes(100, **kw25),
        "total_B": kv_bytes(300, **kw25),
        "total_MiB": kv_bytes(300, **kw25) / MiB,
    }
    return rows


# ---------------------------------------------------------------------------
# 小模型：RoPE + GQA + RMSNorm + SwiGLU，注意力从“KV 存在哪”里解耦
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    vocab: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 8
    n_kv: int = 2  # GQA：8 个 Q 头共用 2 组 KV
    d_ff: int = 384
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def rope(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """x: [B, H, T, d]，pos: [B, T]。rotate-half 写法。"""
    d = x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.to(torch.float32)[:, None, :, None] * inv  # [B, 1, T, d/2]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Layer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        hd = c.head_dim
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.wq = nn.Linear(c.d_model, c.n_heads * hd, bias=False)
        self.wk = nn.Linear(c.d_model, c.n_kv * hd, bias=False)
        self.wv = nn.Linear(c.d_model, c.n_kv * hd, bias=False)
        self.wo = nn.Linear(c.n_heads * hd, c.d_model, bias=False)
        self.gate = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.up = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x, pos, layer_id: int, cache):
        c, (b, t, _) = self.c, x.shape
        h = self.n1(x)
        q = self.wq(h).view(b, t, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.wk(h).view(b, t, c.n_kv, c.head_dim).transpose(1, 2)
        v = self.wv(h).view(b, t, c.n_kv, c.head_dim).transpose(1, 2)
        q, k = rope(q, pos, c.rope_base), rope(k, pos, c.rope_base)
        # 只有 K、V 交给缓存；缓存决定存哪、返回该读的全部历史和可见性掩码
        k_all, v_all, allowed = cache.write_and_read(layer_id, k, v, pos)
        rep = c.n_heads // c.n_kv
        k_all, v_all = k_all.repeat_interleave(rep, 1), v_all.repeat_interleave(rep, 1)
        s = (q @ k_all.transpose(-1, -2)).float() / math.sqrt(c.head_dim)
        s = s.masked_fill(~allowed[:, None], float("-inf"))
        o = (torch.softmax(s, -1).to(v_all.dtype) @ v_all).transpose(1, 2).reshape(b, t, -1)
        x = x + self.wo(o)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class TinyLM(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        # 随机权重下让 logits 拉开（std≈4），贪心解码不会因为 1e-6 的误差选到另一个 token
        nn.init.normal_(self.head.weight, std=4.0 / math.sqrt(c.d_model))

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor, cache) -> torch.Tensor:
        x = self.emb(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, pos, i, cache)
        return self.head(self.norm(x)).float()


class NoCache:
    """不缓存：本次传进来的就是全部历史，只加因果掩码。"""

    def write_and_read(self, layer_id, k, v, pos):
        allowed = pos[:, None, :] <= pos[:, :, None]  # [B, Tq, Tk]
        return k, v, allowed


class ContiguousCache:
    """第 5 节的 naive 做法：每层一段连续张量，Decode 时 torch.cat 追加（每次都分配新内存再拷贝）。

    只支持 batch 内所有请求等长（变长就得 padding，正是第 5 节说的问题）。
    """

    def __init__(self, n_layers: int):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.copied_bytes = 0  # torch.cat 搬了多少字节

    def write_and_read(self, layer_id, k, v, pos):
        if self.k[layer_id] is None:
            self.k[layer_id], self.v[layer_id] = k, v
        else:
            old = self.k[layer_id]
            self.copied_bytes += 2 * old.numel() * old.element_size()
            self.k[layer_id] = torch.cat([old, k], 2)
            self.v[layer_id] = torch.cat([self.v[layer_id], v], 2)
        k_all = self.k[layer_id]
        kpos = torch.arange(k_all.shape[2], device=k.device)
        allowed = kpos[None, None, :] <= pos[:, :, None]
        return k_all, self.v[layer_id], allowed

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)


# ---------------------------------------------------------------------------
# 分页 KV：block 池、引用计数、按块前缀复用
# ---------------------------------------------------------------------------


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    """全局空闲池 + 引用计数。block 是 KV Cache 的分页单位（第 3.3 节）。"""

    def __init__(self, n_blocks: int):
        self.n_blocks = n_blocks
        self.free = list(range(n_blocks - 1, -1, -1))
        self.ref = [0] * n_blocks
        self.peak_used = 0

    @property
    def used(self) -> int:
        return self.n_blocks - len(self.free)

    def alloc(self) -> int:
        if not self.free:
            raise OutOfBlocks("KV 池用完了")
        b = self.free.pop()
        self.ref[b] = 1
        self.peak_used = max(self.peak_used, self.used)
        return b

    def incref(self, b: int) -> None:
        assert self.ref[b] > 0, "不能给空闲 block 加引用"
        self.ref[b] += 1

    def decref(self, b: int) -> None:
        assert self.ref[b] > 0, f"block {b} 引用计数已经是 0"
        self.ref[b] -= 1
        if self.ref[b] == 0:  # 降为 0 才归还空闲池
            self.free.append(b)


class PrefixCache:
    """把写满的 block 按“从开头到这一块的全部 token”做键记下来，后来的请求前缀相同就直接引用。

    缓存自己对每个 block 持一份引用；请求结束后 block 不会立刻回池，等池子不够时按最久未用淘汰。
    """

    def __init__(self, alloc: BlockAllocator, block_size: int):
        self.alloc, self.bs = alloc, block_size
        self.table: dict[tuple, int] = {}  # 前缀 token 元组 -> block id
        self.last_use: dict[tuple, int] = {}
        self.clock = 0

    def match(self, tokens: list[int]) -> list[int]:
        blocks = []
        for i in range(len(tokens) // self.bs):
            key = tuple(tokens[: (i + 1) * self.bs])
            b = self.table.get(key)
            if b is None:
                break
            self.clock += 1
            self.last_use[key] = self.clock
            blocks.append(b)
        return blocks

    def insert(self, tokens: list[int], blocks: list[int]) -> None:
        for i in range(min(len(tokens) // self.bs, len(blocks))):
            key = tuple(tokens[: (i + 1) * self.bs])
            if key not in self.table:
                self.alloc.incref(blocks[i])
                self.table[key] = blocks[i]
            self.clock += 1
            self.last_use[key] = self.clock

    def evict(self, need: int) -> int:
        """淘汰只被缓存引用（ref==1）的叶子块，最久未用的先走。

        只能从叶子（没有更长的已缓存前缀接在它后面）开始删：先删父块，子块就再也匹配不到，白占着显存。
        删掉一个叶子后它的父块可能变成叶子，所以循环挑。
        """
        freed = 0
        while freed < need:
            parents = {k[: -self.bs] for k in self.table if len(k) > self.bs}
            cands = [k for k, b in self.table.items() if self.alloc.ref[b] == 1 and k not in parents]
            if not cands:
                break
            key = min(cands, key=lambda k: self.last_use[k])
            self.alloc.decref(self.table.pop(key))
            self.last_use.pop(key)
            freed += 1
        return freed

    def clear(self) -> None:
        for b in self.table.values():
            self.alloc.decref(b)
        self.table.clear()
        self.last_use.clear()


@dataclass
class Req:
    rid: int
    prompt: list[int]
    max_new: int
    out: list[int] = None
    blocks: list[int] = None
    seq_len: int = 0  # 已写进 KV 的 token 数
    prefix_hit: int = 0
    own_blocks: int = 0  # 结束时自己分配（非命中复用）的 block 数
    step_logits: list = None
    _n_new: int | None = None

    def __post_init__(self):
        self.out, self.blocks, self.step_logits = [], [], []

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.out

    @property
    def done(self) -> bool:
        return len(self.out) >= self.max_new


class PagedKV:
    """每层一个 [n_blocks, block_size, n_kv, d] 的池；请求用 block table 找自己的 KV。

    write_and_read 支持一个 batch 里请求长度各不相同：按 slot 写，按 block table gather 回来，
    padding 位置在掩码里屏蔽。
    """

    def __init__(self, c: ModelConfig, n_blocks: int, block_size: int, device, dtype, prefix_cache: bool = True):
        self.c, self.bs = c, block_size
        shape = (n_blocks, block_size, c.n_kv, c.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(c.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(c.n_layers)]
        self.alloc = BlockAllocator(n_blocks)
        self.prefix = PrefixCache(self.alloc, block_size) if prefix_cache else None
        self.device = device
        self.cache_on_release = True  # 结束时把 Decode 写满的块也放进前缀缓存
        self.batch: list[Req] = []  # 当前这次前向涉及的请求

    def pool_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def _alloc(self) -> int:
        try:
            return self.alloc.alloc()
        except OutOfBlocks:
            if self.prefix is None or self.prefix.evict(1) == 0:
                raise
            return self.alloc.alloc()

    def ensure_capacity(self, req: Req, upto: int) -> None:
        while len(req.blocks) * self.bs < upto:
            req.blocks.append(self._alloc())

    def _slots(self, req: Req, start: int, n: int) -> torch.Tensor:
        p = torch.arange(start, start + n)
        tbl = torch.tensor(req.blocks, dtype=torch.long)
        return (tbl[p // self.bs] * self.bs + p % self.bs).to(self.device)

    def write_and_read(self, layer_id, k, v, pos):
        b, _, t, d = k.shape
        kp = self.k[layer_id].view(-1, self.c.n_kv, d)
        vp = self.v[layer_id].view(-1, self.c.n_kv, d)
        lens = []
        for i, req in enumerate(self.batch):
            n_new = t if req._n_new is None else req._n_new  # 右侧 padding 的部分不写
            slots = self._slots(req, req.seq_len, n_new)
            kp[slots] = k[i, :, :n_new].transpose(0, 1)
            vp[slots] = v[i, :, :n_new].transpose(0, 1)
            lens.append(req.seq_len + n_new)
        tk = max(lens)
        k_all = k.new_zeros(b, tk, self.c.n_kv, d)
        v_all = v.new_zeros(b, tk, self.c.n_kv, d)
        for i, req in enumerate(self.batch):
            slots = self._slots(req, 0, lens[i])
            k_all[i, : lens[i]], v_all[i, : lens[i]] = kp[slots], vp[slots]
        kpos = torch.arange(tk, device=k.device)
        lens_t = torch.tensor(lens, device=k.device)
        allowed = (kpos[None, None, :] <= pos[:, :, None]) & (kpos[None, None, :] < lens_t[:, None, None])
        return k_all.transpose(1, 2), v_all.transpose(1, 2), allowed

    def release(self, req: Req) -> None:
        req.own_blocks = len(req.blocks) - req.prefix_hit // self.bs
        if self.prefix is not None and self.cache_on_release:
            self.prefix.insert(req.tokens[: req.seq_len], req.blocks)
        for blk in req.blocks:
            self.alloc.decref(blk)
        req.blocks = []


class PagedEngine:
    """最小的调度循环：新请求逐个 Prefill（命中前缀的部分跳过），然后所有在跑的请求拼一个 batch 做 Decode。"""

    def __init__(self, model: TinyLM, n_blocks: int, block_size: int, prefix_cache: bool = True,
                 keep_logits: bool = False):
        p = next(model.parameters())
        self.model = model
        self.kv = PagedKV(model.c, n_blocks, block_size, p.device, p.dtype, prefix_cache)
        self.keep_logits = keep_logits
        self.prefill_computed = 0  # 真正算过的 Prefill token 数
        self.prefill_total = 0

    @torch.no_grad()
    def _forward(self, reqs: list[Req], chunks: list[list[int]]):
        dev = self.kv.device
        t = max(len(ch) for ch in chunks)
        tok = torch.zeros(len(reqs), t, dtype=torch.long)
        pos = torch.zeros(len(reqs), t, dtype=torch.long)
        for i, (r, ch) in enumerate(zip(reqs, chunks)):
            self.kv.ensure_capacity(r, r.seq_len + len(ch))
            tok[i, : len(ch)] = torch.tensor(ch)
            pos[i] = torch.arange(r.seq_len, r.seq_len + t)
            r._n_new = len(ch)
        self.kv.batch = reqs
        logits = self.model(tok.to(dev), pos.to(dev), self.kv)
        out = []
        for i, (r, ch) in enumerate(zip(reqs, chunks)):
            r.seq_len += len(ch)
            last = logits[i, len(ch) - 1]
            if self.keep_logits:
                r.step_logits.append(last.cpu())
            out.append(int(last.argmax()))
        self.kv.batch = []
        return out

    def prefill(self, req: Req) -> None:
        hit = self.kv.prefix.match(req.prompt) if self.kv.prefix is not None else []
        # 至少留最后一个 token 去算，否则拿不到预测下一个 token 的 logits
        hit = hit[: (len(req.prompt) - 1) // self.kv.bs]
        for blk in hit:
            self.kv.alloc.incref(blk)
        req.blocks = list(hit)
        req.seq_len = req.prefix_hit = len(hit) * self.kv.bs
        rest = req.prompt[req.seq_len :]
        self.prefill_total += len(req.prompt)
        self.prefill_computed += len(rest)
        req.out.append(self._forward([req], [rest])[0])
        if self.kv.prefix is not None:  # Prefill 一结束就把 prompt 的整块登记，同一波后到的请求就能命中
            self.kv.prefix.insert(req.prompt, req.blocks)

    def run(self, reqs: list[Req], max_batch: int = 64) -> list[Req]:
        waiting, running, finished = list(reqs), [], []
        while waiting or running:
            while waiting and len(running) < max_batch:
                r = waiting.pop(0)
                self.prefill(r)
                (finished if r.done else running).append(r)
                if r.done:
                    self.kv.release(r)
            if not running:
                continue
            nxt = self._forward(running, [[r.out[-1]] for r in running])
            still = []
            for r, tok in zip(running, nxt):
                r.out.append(tok)
                if r.done:
                    # 最后一个 token 没写进 KV（不会再被读），seq_len 比 tokens 少 1
                    self.kv.release(r)
                    finished.append(r)
                else:
                    still.append(r)
            running = still
        return finished


# ---------------------------------------------------------------------------
# 三种生成方式
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_recompute(model: TinyLM, prompt: list[int], n: int):
    dev = next(model.parameters()).device
    seq, logits_steps = list(prompt), []
    for _ in range(n):
        t = torch.tensor([seq], device=dev)
        pos = torch.arange(len(seq), device=dev)[None]
        last = model(t, pos, NoCache())[0, -1]
        logits_steps.append(last.cpu())
        seq.append(int(last.argmax()))
    return seq[len(prompt):], logits_steps


@torch.no_grad()
def generate_contiguous(model: TinyLM, prompt: list[int], n: int):
    dev = next(model.parameters()).device
    cache = ContiguousCache(model.c.n_layers)
    t = torch.tensor([prompt], device=dev)
    last = model(t, torch.arange(len(prompt), device=dev)[None], cache)[0, -1]  # Prefill
    out, logits_steps = [int(last.argmax())], [last.cpu()]
    for _ in range(n - 1):  # Decode：每步只送 1 个新 token
        p = torch.tensor([[len(prompt) + len(out) - 1]], device=dev)
        last = model(torch.tensor([[out[-1]]], device=dev), p, cache)[0, -1]
        logits_steps.append(last.cpu())
        out.append(int(last.argmax()))
    return out, logits_steps, cache


def make_prompts(n: int, shared: int, tail: tuple[int, int], vocab: int, seed: int) -> list[list[int]]:
    """n 个请求，开头 shared 个 token 相同（类似共用的 system prompt），后面各自随机。"""
    rng = random.Random(seed)
    sys_prompt = [rng.randrange(vocab) for _ in range(shared)]
    return [sys_prompt + [rng.randrange(vocab) for _ in range(rng.randint(*tail))] for _ in range(n)]


@torch.no_grad()
def run_check(device, dtype=torch.float32, n_req: int = 6, max_new: int = 24, block_size: int = 16,
              seed: int = 0) -> dict:
    torch.manual_seed(seed)
    c = ModelConfig()
    model = TinyLM(c).to(device=device, dtype=dtype).eval()
    prompts = make_prompts(n_req, shared=40, tail=(3, 30), vocab=c.vocab, seed=seed)
    news = [max_new - 3 * i for i in range(n_req)]  # 每个请求生成长度不同，Decode batch 会越变越小

    res = {"device": str(device), "dtype": str(dtype).replace("torch.", "")}
    ref = [generate_recompute(model, p, n) for p, n in zip(prompts, news)]

    # contiguous vs recompute
    err_c, same_c, bytes_ok, copied = 0.0, True, True, 0
    for (p, n), (rt, rl) in zip(zip(prompts, news), ref):
        ct, cl, cache = generate_contiguous(model, p, n)
        same_c &= ct == rt
        err_c = max(err_c, max((a - b).abs().max().item() for a, b in zip(cl, rl)))
        # 最后生成的 token 没有写进 KV：缓存里是 T + l - 1 个位置
        expect = kv_bytes(len(p) + n - 1, c.n_layers, c.n_kv, c.head_dim, torch.tensor([], dtype=dtype).element_size())
        bytes_ok &= cache.nbytes() == expect
        copied += cache.copied_bytes
    res.update(contiguous_max_logit_err=err_c, contiguous_tokens_equal=same_c, contiguous_bytes_match_formula=bytes_ok,
               contiguous_cat_copied_MiB=copied / MiB)

    # paged（带前缀复用，变长 batch）vs recompute
    eng = PagedEngine(model, n_blocks=256, block_size=block_size, prefix_cache=True, keep_logits=True)
    reqs = [Req(i, p, n) for i, (p, n) in enumerate(zip(prompts, news))]
    done = sorted(eng.run(reqs, max_batch=n_req), key=lambda r: r.rid)
    err_p = max(max((a - b).abs().max().item() for a, b in zip(r.step_logits, rl)) for r, (_, rl) in zip(done, ref))
    res.update(
        paged_max_logit_err=err_p,
        paged_tokens_equal=all(r.out == rt for r, (rt, _) in zip(done, ref)),
        paged_prefix_hit_tokens=sum(r.prefix_hit for r in done),
        paged_prefill_computed=eng.prefill_computed,
        paged_prefill_total=eng.prefill_total,
        paged_peak_blocks=eng.kv.alloc.peak_used,
        paged_cached_blocks_after=eng.kv.alloc.used,
    )
    eng.kv.prefix.clear()
    res["paged_leaked_blocks"] = eng.kv.alloc.used  # 清掉前缀缓存后必须是 0

    # 关掉前缀复用：算的 token 应该一个不少
    eng2 = PagedEngine(model, n_blocks=256, block_size=block_size, prefix_cache=False)
    done2 = sorted(eng2.run([Req(i, p, n) for i, (p, n) in enumerate(zip(prompts, news))]), key=lambda r: r.rid)
    res["paged_noprefix_tokens_equal"] = all(r.out == rt for r, (rt, _) in zip(done2, ref))
    res["paged_noprefix_leaked_blocks"] = eng2.kv.alloc.used
    res["paged_noprefix_peak_blocks"] = eng2.kv.alloc.peak_used
    return res


CHECK_TOL = {torch.float32: 1e-4, torch.bfloat16: 0.25}


def check_ok(r: dict, dtype=torch.float32) -> bool:
    tol = CHECK_TOL[dtype]
    return (r["contiguous_max_logit_err"] <= tol and r["paged_max_logit_err"] <= tol
            and r["contiguous_tokens_equal"] and r["paged_tokens_equal"] and r["paged_noprefix_tokens_equal"]
            and r["contiguous_bytes_match_formula"] and r["paged_leaked_blocks"] == 0
            and r["paged_noprefix_leaked_blocks"] == 0 and r["paged_prefix_hit_tokens"] > 0)


# ---------------------------------------------------------------------------
# 第 5 节：几种分配方式各占多少
# ---------------------------------------------------------------------------


@dataclass
class SimConfig:
    n_req: int = 64
    shared: int = 512  # 共用 system prompt 长度
    tail_min: int = 16
    tail_max: int = 256
    out_min: int = 16
    out_max: int = 512
    max_context: int = 4096
    block_size: int = 16
    seed: int = 0


def sim_requests(s: SimConfig):
    rng = random.Random(s.seed)
    return [(s.shared + rng.randint(s.tail_min, s.tail_max), rng.randint(s.out_min, s.out_max)) for _ in range(s.n_req)]


def run_sim(s: SimConfig, model: TinyLM | None = None) -> dict:
    """所有请求同时在跑、都生成到最后一个 token 时（最坏时刻）各方案占多少 token 的 KV。"""
    reqs = sim_requests(s)
    bs = s.block_size
    need = sum(t + l - 1 for t, l in reqs)  # 真正要存的（最后一个 token 不写 KV）
    plans = {
        "reserve_max": s.n_req * s.max_context,
        "contiguous_exact": need,  # 理想情况：提前知道输出多长，一次分配好
        "paged": sum(math.ceil((t + l - 1) / bs) * bs for t, l in reqs),
        "paged_prefix_share": (s.shared // bs) * bs
        + sum(math.ceil((t + l - 1 - (s.shared // bs) * bs) / bs) * bs for t, l in reqs),
    }
    out = {"needed_tokens": need, "plans": {}}
    per_tok = kv_bytes(1, **{k: MODEL_CONFIGS["Qwen3-4B-Thinking-2507"][k] for k in ("n_layers", "n_kv", "head_dim", "dtype_bytes")})
    for k, v in plans.items():
        out["plans"][k] = {"tokens": v, "vs_needed": v / need, "qwen3_4b_GiB": v * per_tok / GiB}
    # 块大小对内部碎片的影响（不共享前缀）
    out["block_size_sweep"] = {
        b: sum(math.ceil((t + l - 1) / b) * b for t, l in reqs) / need - 1 for b in (1, 8, 16, 32, 64, 128, 256)
    }
    out["prefill_tokens"] = sum(t for t, _ in reqs)
    out["prefill_tokens_with_prefix"] = sum(t - (s.shared // bs) * bs for t, _ in reqs) + (s.shared // bs) * bs

    if model is not None:
        # 用 paged 引擎真跑：所有请求一起进 batch，记录 block 池峰值，和上面的账对一下
        rng = random.Random(s.seed + 1)
        sysp = [rng.randrange(model.c.vocab) for _ in range(s.shared)]
        rs = [Req(i, sysp + [rng.randrange(model.c.vocab) for _ in range(t - s.shared)], l) for i, (t, l) in enumerate(reqs)]
        # 第一个请求 Prefill 完就把共享前缀登记进缓存，后面 n-1 个请求都能命中
        # 结束时不再把 Decode 写的块放进缓存（cache_on_release=False），只看共享 system prompt 的效果
        shared_blk = s.shared // bs
        n_blocks = plans["paged_prefix_share"] // bs + s.n_req + 8
        eng = PagedEngine(model, n_blocks=n_blocks, block_size=bs, prefix_cache=True)
        eng.kv.cache_on_release = False
        t0 = time.perf_counter()
        eng.run(rs, max_batch=s.n_req)
        out["engine"] = {
            "pool_blocks": n_blocks,
            "peak_blocks": eng.kv.alloc.peak_used,
            # 账：每个请求自己分到的块之和。共享块由第一个请求分配，算在它头上，只算一份
            "blocks_accounted": sum(r.own_blocks for r in rs),
            "expected_blocks": plans["paged_prefix_share"] // bs,
            "prefix_hit_tokens": sum(r.prefix_hit for r in rs),
            "expected_hit_tokens": (s.n_req - 1) * shared_blk * bs,
            "prefill_computed": eng.prefill_computed,
            "seconds": time.perf_counter() - t0,
            "pool_MiB": eng.kv.pool_bytes() / MiB,
        }
        eng.kv.prefix.clear()
        out["engine"]["leaked_blocks"] = eng.kv.alloc.used
    return out


# ---------------------------------------------------------------------------
# bench：有无 KV Cache 的 Decode 单步耗时
# ---------------------------------------------------------------------------


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_bench(device, dtype=torch.bfloat16, ctx=(128, 512, 1024, 2048), iters: int = 10) -> dict:
    torch.manual_seed(0)
    c = ModelConfig(vocab=32000, d_model=1024, n_layers=8, n_heads=16, n_kv=4, d_ff=2816)
    model = TinyLM(c).to(device=device, dtype=dtype).eval()
    rows = []
    for t in ctx:
        toks = torch.randint(0, c.vocab, (1, t + 1), device=device)
        pos = torch.arange(t + 1, device=device)[None]

        def recompute():
            model(toks, pos, NoCache())

        cache = ContiguousCache(c.n_layers)
        model(toks[:, :t], pos[:, :t], cache)  # Prefill 一次
        base_k = [k.clone() for k in cache.k]
        base_v = [v.clone() for v in cache.v]

        def cached():
            cache.k, cache.v = list(base_k), list(base_v)  # 每次都从 t 个缓存位置开始解码 1 个 token
            model(toks[:, t:], pos[:, t:], cache)

        def timeit(fn):
            for _ in range(2):
                fn()
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            _sync(device)
            return (time.perf_counter() - t0) / iters * 1e3

        r_ms, c_ms = timeit(recompute), timeit(cached)
        rows.append({"ctx": t, "recompute_ms": r_ms, "kv_cache_ms": c_ms, "speedup": r_ms / c_ms,
                     "kv_MiB": kv_bytes(t, c.n_layers, c.n_kv, c.head_dim, 2) / MiB})
    return {"config": asdict(c), "dtype": str(dtype).replace("torch.", ""), "rows": rows}


# ---------------------------------------------------------------------------
# SwanLab（可选）
# ---------------------------------------------------------------------------


class Tracker:
    def __init__(self, mode: str, name: str, config: dict, logdir: str, tags: list[str]):
        self.sw = self.run = None
        if mode == "disabled":
            return
        try:
            import swanlab
        except ImportError:
            print("[swanlab] 未安装，跳过记录", file=sys.stderr)
            return
        self.sw = swanlab
        self.run = swanlab.init(project="zero-to-sglang-ch4", experiment_name=name, config=config, mode=mode,
                                logdir=logdir, tags=tags)

    def log(self, data: dict, step: int | None = None):
        if self.run is not None:
            self.sw.log(data, step=step)

    def text(self, key: str, content: str):
        if self.run is not None:
            self.sw.log({key: self.sw.Text(content)})

    def finish(self):
        if self.run is not None:
            self.sw.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def env_info(device) -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["backend"] = f"ROCm/HIP {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    return info


def fmt_check(r: dict, tol: float) -> list[str]:
    def line(k, v, ok):
        return f"[check] {k:34s} {v!s:>12}  {'OK' if ok else 'FAIL'}"

    return [
        line("contiguous_max_logit_err", f"{r['contiguous_max_logit_err']:.3e}", r["contiguous_max_logit_err"] <= tol),
        line("contiguous_tokens_equal", r["contiguous_tokens_equal"], r["contiguous_tokens_equal"]),
        line("contiguous_bytes_match_formula", r["contiguous_bytes_match_formula"], r["contiguous_bytes_match_formula"]),
        line("paged_max_logit_err", f"{r['paged_max_logit_err']:.3e}", r["paged_max_logit_err"] <= tol),
        line("paged_tokens_equal", r["paged_tokens_equal"], r["paged_tokens_equal"]),
        line("paged_noprefix_tokens_equal", r["paged_noprefix_tokens_equal"], r["paged_noprefix_tokens_equal"]),
        line("paged_prefix_hit_tokens", r["paged_prefix_hit_tokens"], r["paged_prefix_hit_tokens"] > 0),
        line("paged_prefill_computed/total", f"{r['paged_prefill_computed']}/{r['paged_prefill_total']}", True),
        line("paged_peak_blocks (noprefix)", f"{r['paged_peak_blocks']} ({r['paged_noprefix_peak_blocks']})", True),
        line("paged_leaked_blocks", r["paged_leaked_blocks"], r["paged_leaked_blocks"] == 0),
        line("paged_noprefix_leaked_blocks", r["paged_noprefix_leaked_blocks"], r["paged_noprefix_leaked_blocks"] == 0),
        line("contiguous_cat_copied_MiB", f"{r['contiguous_cat_copied_MiB']:.2f}", True),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["toy", "check", "mem", "sim", "bench", "all"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", help="结果写到这个 JSON 文件")
    ap.add_argument("--swanlab-mode", default="disabled", choices=["disabled", "local", "offline", "online"])
    ap.add_argument("--logdir", default="swanlog")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n-req", type=int, default=64, help="sim 的请求数")
    a = ap.parse_args(argv)
    dev = pick_device(a.device)
    env = env_info(dev)
    print("[env] " + "  ".join(f"{k}={v}" for k, v in env.items()))
    tags = [env.get("backend", "cpu").split()[0]] + ([a.tag] if a.tag else [])
    tr = Tracker(a.swanlab_mode, f"ch4-{a.cmd}-{tags[0]}", env, a.logdir, tags)
    result, ok = {"env": env}, True

    if a.cmd in ("toy", "all"):
        r = run_toy()
        result["toy"] = r
        good = r["S_err"] < 5e-4 and r["A_err"] < 5e-4 and r["O_err"] < 5e-4 and r["decode_vs_recompute_err"] < 1e-12
        ok &= good
        print(f"[toy] 正文 S/A/O 最大偏差 {r['S_err']:.1e} / {r['A_err']:.1e} / {r['O_err']:.1e}  {'OK' if good else 'FAIL'}")
        print(f"[toy] Decode a4={r['a4']}  o4={r['o4']}  与整段重算差 {r['decode_vs_recompute_err']:.1e}，缓存 {r['cache_rows']} 行")
        tr.log({f"toy/{k}": v for k, v in r.items() if isinstance(v, float)})

    if a.cmd in ("mem", "all"):
        r = run_mem()
        result["mem"] = r
        print(f"[mem] Qwen3-4B 每 token {r['per_token_B']} B；T=100 Prefill {r['prefill_T100_B']:,} B = {r['prefill_T100_MiB']:.2f} MiB")
        print(f"[mem] 每多 1 token {r['new_token_MiB']:.3f} MiB；T=100,l=1 {r['T100_l1_MiB']:.2f} MiB；T=100,l=200 {r['T100_l200_MiB']:.2f} MiB")
        print(f"[mem] 4K {r['ctx4k_GiB']:.2f} GiB ({r['ctx4k_GB']:.2f} GB)；32K {r['ctx32k_GiB']:.2f} GiB ({r['ctx32k_GB']:.2f} GB)；"
              f"8×32K {r['8x32k_GiB']:.1f} GiB ({r['8x32k_GB']:.1f} GB)；权重 {r['weights_GiB']:.2f} GiB ({r['weights_GB']:.1f} GB)")
        print(f"[mem] 单请求上下文到 {r['kv_equals_weights_at_tokens']:,} token 时 KV 和权重一样大")
        e = r["ex3_qwen25_1p5b"]
        print(f"[mem] 习题 3 Qwen2.5-1.5B：每 token {e['per_token_B']} B，Prefill(T=200) {e['prefill_T200_B']:,} B，"
              f"Decode(l=100) {e['decode_l100_B']:,} B，合计 {e['total_B']:,} B = {e['total_MiB']:.2f} MiB")

    if a.cmd in ("check", "all"):
        for dt in ([torch.float32, torch.bfloat16] if dev.type == "cuda" else [torch.float32]):
            r = run_check(dev, dt)
            good = check_ok(r, dt)
            ok &= good
            result[f"check_{r['dtype']}"] = r
            print(f"[check] ---- {r['dtype']} on {dev} ----")
            for ln in fmt_check(r, CHECK_TOL[dt]):
                print(ln)
            tr.log({f"check_{r['dtype']}/{k}": float(v) for k, v in r.items() if isinstance(v, (int, float, bool))})

    if a.cmd in ("sim", "all"):
        torch.manual_seed(0)
        m = TinyLM(ModelConfig(n_layers=2, d_model=64, n_heads=4, n_kv=2, d_ff=128)).to(dev).eval()
        r = run_sim(SimConfig(n_req=a.n_req), m)
        result["sim"] = r
        print(f"[sim] {a.n_req} 个请求，实际需要 {r['needed_tokens']:,} 个 token 位置")
        for k, v in r["plans"].items():
            print(f"[sim] {k:20s} {v['tokens']:>9,} token  是实际需要的 {v['vs_needed']:6.1%}  按 Qwen3-4B 折合 {v['qwen3_4b_GiB']:6.2f} GiB")
        print("[sim] 块大小 -> 内部碎片  " + "  ".join(f"{b}:{f:.1%}" for b, f in r["block_size_sweep"].items()))
        print(f"[sim] Prefill 要算的 token {r['prefill_tokens']:,}，共享前缀后 {r['prefill_tokens_with_prefix']:,}")
        e = r["engine"]
        good = (e["blocks_accounted"] == e["expected_blocks"] and e["prefix_hit_tokens"] == e["expected_hit_tokens"]
                and e["peak_blocks"] <= e["pool_blocks"] and e["leaked_blocks"] == 0)
        ok &= good
        print(f"[sim] paged 引擎实跑：各请求分到的块之和 = {e['blocks_accounted']}（账面 {e['expected_blocks']}），"
              f"池峰值 {e['peak_blocks']}，前缀命中 {e['prefix_hit_tokens']:,} token（应为 {e['expected_hit_tokens']:,}），"
              f"实算 Prefill {e['prefill_computed']:,}，泄漏 {e['leaked_blocks']}，"
              f"{e['seconds']:.1f}s  {'OK' if good else 'FAIL'}")
        tr.log({f"sim/{k}_vs_needed": v["vs_needed"] for k, v in r["plans"].items()})

    if a.cmd in ("bench", "all"):
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        r = run_bench(dev, dt, ctx=(128, 512, 1024, 2048) if dev.type == "cuda" else (64, 256))
        result["bench"] = r
        for row in r["rows"]:
            print(f"[bench] {r['dtype']:8s} ctx={row['ctx']:5d}  重算 {row['recompute_ms']:8.2f} ms  "
                  f"KV Cache {row['kv_cache_ms']:6.2f} ms  快 {row['speedup']:5.1f}x  KV {row['kv_MiB']:.1f} MiB")
            tr.log({"bench/recompute_ms": row["recompute_ms"], "bench/kv_cache_ms": row["kv_cache_ms"],
                    "bench/speedup": row["speedup"]}, step=row["ctx"])

    tr.text("result", json.dumps(result, ensure_ascii=False, indent=1, default=str))
    tr.finish()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=str)
    print("[done] " + ("全部通过" if ok else "有检查没通过"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
