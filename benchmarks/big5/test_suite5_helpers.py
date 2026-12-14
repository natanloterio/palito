#!/usr/bin/env python3
"""Offline unit tests for Suite 5 benchmark helpers (CPU-only, no GPU or network)."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_big5  # noqa: E402


class TestPercentileAndLatency(unittest.TestCase):
    def test_percentile_empty_and_single(self):
        self.assertIsNone(run_big5.percentile([], 50.0))
        self.assertEqual(run_big5.percentile([42.5], 50.0), 42.5)
        self.assertEqual(run_big5.percentile([42.5], 95.0), 42.5)

    def test_percentile_linear_interpolation(self):
        vals = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(run_big5.percentile(vals, 50.0), 25.0, places=6)
        self.assertAlmostEqual(run_big5.percentile(vals, 0.0), 10.0, places=6)
        self.assertAlmostEqual(run_big5.percentile(vals, 100.0), 40.0, places=6)
        # pos = 0.95 * 3 = 2.85 -> 0.15 * 30 + 0.85 * 40 = 38.5
        self.assertAlmostEqual(run_big5.percentile(vals, 95.0), 38.5, places=6)

        vals101 = [float(i) for i in range(101)]
        self.assertAlmostEqual(run_big5.percentile(vals101, 50.0), 50.0, places=6)
        self.assertAlmostEqual(run_big5.percentile(vals101, 95.0), 95.0, places=6)

    def test_percentile_invalid_bounds(self):
        with self.assertRaises(ValueError):
            run_big5.percentile([1.0, 2.0], -1.0)
        with self.assertRaises(ValueError):
            run_big5.percentile([1.0, 2.0], 101.0)

    def test_summarize_latency_metrics(self):
        samples = [
            {"ttft_ms": 100.0, "itl_ms_p50": 5.0, "itl_ms_p95": 8.0},
            {"ttft_ms": 120.0, "itl_ms_p50": 6.0, "itl_ms_p95": 10.0},
            {"ttft_ms": 140.0, "itl_ms_p50": 7.0, "itl_ms_p95": 12.0},
            {"ttft_ms": 200.0, "itl_ms_p50": 9.0, "itl_ms_p95": 20.0},
        ]
        summary = run_big5.summarize_latency_metrics(samples)
        self.assertEqual(summary["ttft_ms_median"], 130.0)
        self.assertEqual(summary["ttft_ms_p50"], 130.0)
        # pos = 0.95 * 3 = 2.85 -> 0.15 * 140 + 0.85 * 200 = 191.0
        self.assertEqual(summary["ttft_ms_p95"], 191.0)
        self.assertEqual(summary["itl_ms_p50"], 6.5)
        # pos = 0.95 * 3 = 2.85 -> 0.15 * 12 + 0.85 * 20 = 18.8
        self.assertEqual(summary["itl_ms_p95"], 18.8)

    def test_summarize_latency_metrics_missing_itl(self):
        samples = [
            {"ttft_ms": 50.0, "itl_ms_p50": None, "itl_ms_p95": None},
            {"ttft_ms": 70.0, "itl_ms_p50": None, "itl_ms_p95": None},
        ]
        summary = run_big5.summarize_latency_metrics(samples)
        self.assertEqual(summary["ttft_ms_p50"], 60.0)
        self.assertIsNone(summary["itl_ms_p50"])
        self.assertIsNone(summary["itl_ms_p95"])


class TestConcurrenciesAndServerSizing(unittest.TestCase):
    def test_parse_concurrencies_default_and_custom(self):
        self.assertEqual(run_big5.parse_concurrencies(None), [1, 2, 4, 8, 16])
        self.assertEqual(
            run_big5.parse_concurrencies("1,4,8,16,32,64"),
            [1, 4, 8, 16, 32, 64],
        )
        self.assertEqual(
            run_big5.parse_concurrencies(" 64, 1, 16, 16, 4 "),
            [1, 4, 16, 64],
        )

    def test_parse_concurrencies_errors(self):
        for bad in ("", "   ", ",", "0,4", "-2,8", "1,abc"):
            with self.assertRaises(ValueError):
                run_big5.parse_concurrencies(bad)

    def test_size_palito_suite5_server(self):
        self.assertEqual(
            run_big5.size_palito_suite5_server([1, 2, 4, 8, 16]),
            (16, 65536, 4096),
        )
        self.assertEqual(
            run_big5.size_palito_suite5_server([1, 4, 8, 16, 32]),
            (32, 131072, 4096),
        )
        self.assertEqual(
            run_big5.size_palito_suite5_server([1, 4, 8, 16, 32, 64]),
            (64, 262144, 4096),
        )
        # Capped at MAX_SLOTS=64
        self.assertEqual(
            run_big5.size_palito_suite5_server([1, 64, 128]),
            (64, 262144, 4096),
        )


class TestMultiTenantPrompts(unittest.TestCase):
    def test_build_multi_tenant_prefixes_distinct(self):
        corpus = " ".join(f"word{i}" for i in range(5000))
        prefixes = run_big5.build_multi_tenant_prefixes(corpus, num_tenants=4, words_per_tenant=1000)
        self.assertEqual(len(prefixes), 4)
        self.assertEqual(len(set(prefixes)), 4)
        # Verify disjoint tenant headers and content windows
        self.assertTrue(prefixes[0].startswith("[Tenant 1 System Prompt — Domain A] word0 "))
        self.assertTrue(prefixes[1].startswith("[Tenant 2 System Prompt — Domain B] word1000 "))
        self.assertTrue(prefixes[2].startswith("[Tenant 3 System Prompt — Domain C] word2000 "))
        self.assertTrue(prefixes[3].startswith("[Tenant 4 System Prompt — Domain D] word3000 "))

    def test_build_multi_tenant_prefixes_short_corpus_wraps(self):
        prefixes = run_big5.build_multi_tenant_prefixes("alpha beta gamma", num_tenants=4, words_per_tenant=5)
        self.assertEqual(len(prefixes), 4)
        self.assertEqual(len(set(prefixes)), 4)

    def test_build_sweep_prompts_interleaved_multi_tenant(self):
        tenants = [f"[T{t}] body{t}" for t in range(4)]
        prompts_on = run_big5.build_sweep_prompts(
            concurrency=8,
            repeat_idx=0,
            shared_prefix="UNUSED",
            prefix_cache=True,
            tenant_prefixes=tenants,
        )
        self.assertEqual(len(prompts_on), 8)
        for i, pr in enumerate(prompts_on):
            self.assertTrue(pr.startswith(tenants[i % 4]))
            self.assertIn(f"[Pass 1 Tenant {(i % 4) + 1}]", pr)

        prompts_off = run_big5.build_sweep_prompts(
            concurrency=8,
            repeat_idx=1,
            shared_prefix="UNUSED",
            prefix_cache=False,
            tenant_prefixes=tenants,
        )
        for i, pr in enumerate(prompts_off):
            self.assertTrue(pr.startswith(f"[Cold c8-r2-t{(i % 4) + 1}-q{i + 1}] {tenants[i % 4]}"))

    def test_build_sweep_prompts_single_tenant_backwards_compat(self):
        prompts = run_big5.build_sweep_prompts(
            concurrency=2,
            repeat_idx=0,
            shared_prefix="SHARED",
            prefix_cache=True,
            tenant_prefixes=None,
        )
        self.assertEqual(
            prompts[0],
            "SHARED [Pass 1] Question 1: explain component #1 and list 3 key invariants.",
        )


class TestStreamChatSseItl(unittest.TestCase):
    def test_stream_chat_sse_computes_ttft_and_itl(self):
        sse_lines = [
            f"data: {json.dumps({'choices': [{'delta': {'content': 'a'}}]})}\n".encode(),
            f"data: {json.dumps({'choices': [{'delta': {'content': 'b'}}]})}\n".encode(),
            f"data: {json.dumps({'choices': [{'delta': {'content': 'c'}}]})}\n".encode(),
            f"data: {json.dumps({'choices': [{'delta': {'content': 'd'}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 8}}})}\n".encode(),
            b"data: [DONE]\n",
        ]

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(sse_lines)

        # t_start=1.000, chunk1=1.100 (TTFT=100ms), chunk2=1.110 (ITL=10ms),
        # chunk3=1.130 (ITL=20ms), chunk4=1.170 (ITL=40ms), [DONE]=1.175
        fake_times = iter([1.000, 1.100, 1.110, 1.130, 1.170, 1.175])
        with mock.patch.object(run_big5.urllib.request, "urlopen", return_value=FakeResp()), \
             mock.patch.object(run_big5.time, "perf_counter", side_effect=lambda: next(fake_times)):
            res = run_big5.stream_chat_sse(
                "http://127.0.0.1:9999",
                "test-model",
                "hello",
                max_tokens=16,
                return_text=True,
            )

        self.assertEqual(res["text"], "abcd")
        self.assertEqual(res["cached_tokens"], 8)
        self.assertEqual(res["ttft_ms"], 100.0)
        # ITLs sorted: [10.0, 20.0, 40.0] -> p50=20.0, p95=0.1*20 + 0.9*40 = 38.0
        self.assertEqual(res["itl_ms_p50"], 20.0)
        self.assertEqual(res["itl_ms_p95"], 38.0)


if __name__ == "__main__":
    unittest.main()
