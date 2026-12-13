"""transformer_ch1.py 的单元测试。CPU 上几十秒跑完；有 GPU（CUDA 或 ROCm）时额外在 GPU 上跑一遍对数。

    python -m unittest -v test_transformer_ch1.py
"""

import importlib.util
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import torch
except ImportError:  # 只装了站点依赖的环境：整体跳过
    torch = None

HAS_SWANLAB = importlib.util.find_spec("swanlab") is not None


@unittest.skipIf(torch is None, "需要 PyTorch")
class TestComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import transformer_ch1 as m

        cls.m = m
        torch.manual_seed(0)

    def test_pe_formula_and_range(self):
        pe = self.m.sinusoidal_pe(50, 512)
        self.assertEqual(tuple(pe.shape), (50, 512))
        for pos, i in [(0, 0), (7, 3), (49, 255)]:
            w = pos / 10000 ** (2 * i / 512)
            self.assertAlmostEqual(pe[pos, 2 * i].item(), math.sin(w), places=6)
            self.assertAlmostEqual(pe[pos, 2 * i + 1].item(), math.cos(w), places=6)
        self.assertLessEqual(pe.abs().max().item(), 1.0)
        # 第 0 个位置：sin 维全 0，cos 维全 1
        self.assertTrue(torch.all(pe[0, 0::2] == 0))
        self.assertTrue(torch.all(pe[0, 1::2] == 1))

    def test_pe_odd_dim_rejected(self):
        with self.assertRaises(ValueError):
            self.m.sinusoidal_pe(4, 7)

    def test_pe_relative_shift_is_linear(self):
        # 第 1 章 4.1：PE(pos+k) 可以写成 PE(pos) 的线性变换，且只依赖 k（每对维度上是一个旋转）
        d, k = 16, 3
        pe = self.m.sinusoidal_pe(40, d).double()
        freqs = 1.0 / torch.pow(10000.0, torch.arange(0, d, 2, dtype=torch.float64) / d)
        c, s = torch.cos(k * freqs), torch.sin(k * freqs)
        sin_p, cos_p = pe[:-k, 0::2], pe[:-k, 1::2]
        self.assertTrue(torch.allclose(pe[k:, 0::2], sin_p * c + cos_p * s, atol=1e-6))
        self.assertTrue(torch.allclose(pe[k:, 1::2], cos_p * c - sin_p * s, atol=1e-6))

    def test_mha_shapes_and_attention_rows_sum_to_one(self):
        mha = self.m.MultiHeadAttention(64, 8)
        x = torch.randn(2, 10, 64)
        y = mha(x, self.m.causal_mask(10), keep_attn=True)
        self.assertEqual(tuple(y.shape), (2, 10, 64))
        self.assertEqual(tuple(mha.last_attn.shape), (2, 8, 10, 10))
        self.assertTrue(torch.allclose(mha.last_attn.sum(-1), torch.ones(2, 8, 10), atol=1e-5))
        # 因果掩码：上三角严格为 0
        self.assertEqual(mha.last_attn.triu(diagonal=1).abs().max().item(), 0.0)

    def test_mha_rejects_bad_heads(self):
        with self.assertRaises(ValueError):
            self.m.MultiHeadAttention(10, 3)

    def test_matches_pytorch_reference_cpu(self):
        res = self.m.run_check(torch.device("cpu"), d_model=128, n_heads=8, d_ff=512, seq=16, batch=2)
        for k in ("mha_max_err", "layernorm_max_err", "block_max_err"):
            self.assertLess(res[k], 1e-4, k)
        self.assertEqual(res["causal_leak"], 0.0)
        self.assertEqual(res["block_params"], res["block_params_formula"])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "没有 GPU")
    def test_matches_pytorch_reference_gpu(self):
        res = self.m.run_check(torch.device("cuda"), d_model=128, n_heads=8, d_ff=512, seq=16, batch=2)
        for k in ("mha_max_err", "layernorm_max_err", "block_max_err"):
            self.assertLess(res[k], 1e-4, k)
        self.assertEqual(res["causal_leak"], 0.0)

    def test_layernorm_output_statistics(self):
        ln = self.m.LayerNorm(32)
        y = ln(torch.randn(4, 5, 32) * 7 + 3)
        self.assertTrue(torch.allclose(y.mean(-1), torch.zeros(4, 5), atol=1e-5))
        self.assertTrue(torch.allclose(y.var(-1, unbiased=False), torch.ones(4, 5), atol=1e-3))

    def test_ffn_is_relu_between_two_linears(self):
        ffn = self.m.FeedForward(8, 32)
        x = torch.randn(3, 8)
        manual = ffn.lin2(torch.clamp(ffn.lin1(x), min=0))
        self.assertTrue(torch.allclose(ffn(x), manual))
        self.assertEqual(tuple(ffn.lin1.weight.shape), (32, 8))

    def test_noam_lr_peaks_at_warmup(self):
        lr = [self.m.noam_lr(s, 128, 200, 1.0) for s in range(1, 1000)]
        self.assertEqual(max(range(len(lr)), key=lr.__getitem__) + 1, 200)

    def test_reverse_batch(self):
        g = torch.Generator().manual_seed(0)
        inp, tgt = self.m.make_batch(4, 5, g, "cpu")
        self.assertEqual(tuple(inp.shape), (4, 10))
        self.assertTrue(torch.all(inp[:, 5] == self.m.SEP))
        self.assertTrue(torch.all(tgt[:, :5] == -100))
        full = torch.cat([inp, tgt[:, -1:]], 1)
        self.assertTrue(torch.equal(full[:, 6:], full[:, :5].flip(1)))

    def test_short_training_learns(self):
        cfg = self.m.TrainConfig(d_model=64, n_heads=4, d_ff=128, n_layers=2, n_digits=4,
                                 batch=64, steps=300, warmup=50, eval_every=300)
        r = self.m.run_train(torch.device("cpu"), cfg, verbose=False)
        # 4 位数字倒序，随机猜的 token 准确率是 0.1
        self.assertGreater(r["final"]["eval/token_acc"], 0.6)

    def test_cli_check_exit_code(self):
        self.assertEqual(self.m.main(["check", "--device", "cpu"]), 0)

    @unittest.skipUnless(HAS_SWANLAB, "没装 swanlab")
    def test_swanlab_offline_writes_run(self):
        with tempfile.TemporaryDirectory() as d:
            rc = self.m.main(["train", "--device", "cpu", "--steps", "20", "--swanlab-mode", "offline",
                              "--logdir", d, "--tag", "unittest"])
            self.assertEqual(rc, 0)
            runs = [p for p in os.listdir(d) if p.startswith("run-")]
            self.assertEqual(len(runs), 1, os.listdir(d))

    @unittest.skipUnless(HAS_SWANLAB, "没装 swanlab")
    def test_tracker_skips_images_without_pillow(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            tr = self.m.Tracker("offline", "unittest", "no-pillow", {}, d, [])
            try:
                with mock.patch.object(tr.sw, "Image", side_effect=ImportError("no PIL")):
                    tr.image("viz/x", self.m.heatmap_uint8(torch.eye(4)), "x", step=0)
                self.assertTrue(tr.no_media)
                tr.log({"a": 1.0}, step=1)  # 标量照常记录
            finally:
                tr.finish()


@unittest.skipIf(torch is None or not HAS_SWANLAB, "需要 PyTorch 和 swanlab")
class TestSwanLabPage(unittest.TestCase):
    """Diy-LLM《SwanLab 使用介绍》里的用法逐条跑（verify_swanlab.py）。"""

    def test_page_usages(self):
        import verify_swanlab

        self.assertEqual(verify_swanlab.main(), 0)


if __name__ == "__main__":
    unittest.main()
