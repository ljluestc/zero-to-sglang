"""kv_cache_ch4.py 的单元测试。CPU 上十几秒跑完；有 GPU（CUDA 或 ROCm）时额外在 GPU 上跑一遍对数。

    python -m unittest -v test_kv_cache_ch4.py
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import torch
except ImportError:  # 只装了站点依赖的环境：整体跳过
    torch = None

HAS_GPU = torch is not None and torch.cuda.is_available()


@unittest.skipIf(torch is None, "需要 PyTorch")
class TestToyAndFormula(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import kv_cache_ch4 as m

        cls.m = m

    def test_toy_matches_chapter(self):
        r = self.m.run_toy()
        # 正文保留 3 位小数
        for k in ("S_err", "A_err", "O_err"):
            self.assertLess(r[k], 5e-4, k)
        self.assertEqual(r["cache_rows"], 4)
        self.assertLess(r["decode_vs_recompute_err"], 1e-12)
        self.assertAlmostEqual(sum(r["a4"]), 1.0, places=3)

    def test_formula_chapter_numbers(self):
        r = self.m.run_mem()
        self.assertEqual(r["prefill_T100_B"], 14_745_600)
        self.assertAlmostEqual(r["prefill_T100_MiB"], 14.06, places=2)
        self.assertAlmostEqual(r["new_token_MiB"], 0.141, places=3)
        self.assertAlmostEqual(r["T100_l1_MiB"], 14.20, places=2)
        self.assertAlmostEqual(r["T100_l200_MiB"], 42.19, places=2)
        # 正文写的 GB 其实是 GiB（2^30）
        self.assertAlmostEqual(r["ctx4k_GiB"], 0.5625, places=4)
        self.assertAlmostEqual(r["ctx32k_GiB"], 4.5, places=4)
        self.assertAlmostEqual(r["8x32k_GiB"], 36.0, places=4)
        self.assertAlmostEqual(r["weights_GiB"], 7.45, places=2)

    def test_exercise3(self):
        e = self.m.run_mem()["ex3_qwen25_1p5b"]
        self.assertEqual(e["per_token_B"], 28 * 2 * 2 * 128 * 2)
        self.assertEqual(e["total_B"], e["prefill_T200_B"] + e["decode_l100_B"])
        self.assertEqual(e["total_B"], 8_601_600)


@unittest.skipIf(torch is None, "需要 PyTorch")
class TestAllocator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import kv_cache_ch4 as m

        cls.m = m

    def test_refcount_returns_to_pool_only_at_zero(self):
        a = self.m.BlockAllocator(4)
        b = a.alloc()
        a.incref(b)
        a.decref(b)
        self.assertEqual(a.used, 1)
        a.decref(b)
        self.assertEqual(a.used, 0)
        with self.assertRaises(AssertionError):
            a.decref(b)

    def test_out_of_blocks(self):
        a = self.m.BlockAllocator(2)
        a.alloc(), a.alloc()
        with self.assertRaises(self.m.OutOfBlocks):
            a.alloc()

    def test_prefix_match_full_blocks_only_and_evict(self):
        a = self.m.BlockAllocator(8)
        pc = self.m.PrefixCache(a, 4)
        blocks = [a.alloc() for _ in range(3)]
        toks = list(range(10))  # 2 个整块 + 半块
        pc.insert(toks, blocks)
        self.assertEqual(len(pc.table), 2)
        self.assertEqual(pc.match(list(range(9)) + [99]), blocks[:2])
        self.assertEqual(pc.match([0, 1, 2, 7, 4, 5, 6, 7]), [])  # 第一块就不同
        for b in blocks:
            a.decref(b)
        self.assertEqual(a.used, 2)  # 缓存还拿着两块
        self.assertEqual(pc.evict(1), 1)
        self.assertEqual(pc.match(toks), blocks[:1])  # 先淘汰长前缀，短前缀还在
        pc.clear()
        self.assertEqual(a.used, 0)


@unittest.skipIf(torch is None, "需要 PyTorch")
class TestEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import kv_cache_ch4 as m

        cls.m = m

    def _check(self, device, dtype):
        r = self.m.run_check(torch.device(device), dtype, n_req=4, max_new=12)
        self.assertTrue(self.m.check_ok(r, dtype), r)
        self.assertLess(r["paged_prefill_computed"], r["paged_prefill_total"])
        self.assertLess(r["paged_peak_blocks"], r["paged_noprefix_peak_blocks"])

    def test_cache_matches_recompute_cpu(self):
        self._check("cpu", torch.float32)

    @unittest.skipUnless(HAS_GPU, "没有 GPU")
    def test_cache_matches_recompute_gpu_fp32(self):
        self._check("cuda", torch.float32)

    @unittest.skipUnless(HAS_GPU, "没有 GPU")
    def test_cache_matches_recompute_gpu_bf16(self):
        self._check("cuda", torch.bfloat16)

    def test_corrupted_cache_is_detected(self):
        """确认对数真能发现错：改坏一个 block，logits 就对不上。"""
        m = self.m
        torch.manual_seed(0)
        model = m.TinyLM(m.ModelConfig()).eval()
        prompt = m.make_prompts(1, 40, (3, 30), 256, 0)[0]
        _, ref = m.generate_recompute(model, prompt, 3)
        eng = m.PagedEngine(model, 64, 16, prefix_cache=False, keep_logits=True)
        req = m.Req(0, prompt, 3)
        eng.prefill(req)
        eng.kv.k[0][req.blocks[0], 0] += 1.0  # 第 0 层第 1 个 token 的 K 改坏
        nxt = eng._forward([req], [[req.out[-1]]])
        self.assertIsInstance(nxt[0], int)
        self.assertGreater((req.step_logits[1] - ref[1]).abs().max().item(), 1e-3)

    def test_variable_length_batch_decode(self):
        """长度不同的请求拼一个 batch 解码，结果和各自单独解码相同。"""
        m = self.m
        torch.manual_seed(1)
        model = m.TinyLM(m.ModelConfig()).eval()
        prompts = [[1, 2, 3], list(range(5, 45)), list(range(100, 117))]
        ref = [m.generate_recompute(model, p, 5)[0] for p in prompts]
        eng = m.PagedEngine(model, 32, 8, prefix_cache=False)
        done = sorted(eng.run([m.Req(i, p, 5) for i, p in enumerate(prompts)]), key=lambda r: r.rid)
        self.assertEqual([r.out for r in done], ref)
        self.assertEqual(eng.kv.alloc.used, 0)

    def test_sim_accounting(self):
        m = self.m
        torch.manual_seed(0)
        model = m.TinyLM(m.ModelConfig(n_layers=1, d_model=32, n_heads=2, n_kv=1, d_ff=64)).eval()
        s = m.SimConfig(n_req=6, shared=64, tail_max=40, out_max=40)
        r = m.run_sim(s, model)
        e = r["engine"]
        self.assertEqual(e["blocks_accounted"], e["expected_blocks"])
        self.assertEqual(e["prefix_hit_tokens"], e["expected_hit_tokens"])
        self.assertEqual(e["leaked_blocks"], 0)
        self.assertGreater(r["plans"]["reserve_max"]["vs_needed"], r["plans"]["paged"]["vs_needed"])
        self.assertLess(r["plans"]["paged_prefix_share"]["vs_needed"], 1.0)

    def test_cli_exit_code(self):
        self.assertEqual(self.m.main(["toy"]), 0)
        self.assertEqual(self.m.main(["mem"]), 0)
        self.assertEqual(self.m.main(["check", "--device", "cpu"]), 0)


if __name__ == "__main__":
    unittest.main()
