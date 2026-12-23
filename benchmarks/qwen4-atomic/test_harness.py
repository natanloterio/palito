"""Unit tests for the graders and the command templates (no GPU, no server).

    python3 -m unittest benchmarks/qwen4-atomic/test_harness.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from accuracy import extract_final_number, grade_tool_call, load_gsm8k, numbers_equal  # noqa: E402
from plot import summary as plot_summary  # noqa: E402
from run_matrix import (ab_schedule, cfg_with_palito_bin, compute_ab_stats,  # noqa: E402
                        extract_cell_metrics, format_ab_summary, format_cell_summary,
                        parse_args, student_t_crit, summarize_ab_cell)
from servers import load_config, palito_extra_args, render_cmd  # noqa: E402
from tool_cases import CASES, TOOLS  # noqa: E402
import workloads  # noqa: E402
from workloads import C1_PROMPTS, repeat_means, run_c1, summarize_samples  # noqa: E402


class FinalNumber(unittest.TestCase):
    def test_marker_wins_over_later_numbers(self):
        self.assertEqual(extract_final_number("so 3+4=7\n#### 1,234\nchecked 5 times"), "1234")

    def test_last_marker(self):
        self.assertEqual(extract_final_number("#### 3\nwait, fix: #### 5."), "5")

    def test_dollar_and_bold(self):
        self.assertEqual(extract_final_number("**#### $18**"), "18")

    def test_boxed_and_fallback(self):
        self.assertEqual(extract_final_number(r"answer \boxed{42}"), "42")
        self.assertEqual(extract_final_number("she pays 12.50 then 3 more"), "3")
        self.assertIsNone(extract_final_number("no digits here"))

    def test_numeric_equality(self):
        self.assertTrue(numbers_equal("18.0", "18"))
        self.assertFalse(numbers_equal("17", "18"))
        self.assertFalse(numbers_equal(None, "18"))


class ToolGrading(unittest.TestCase):
    def call(self, name, args):
        return ({"name": name, "arguments": json.dumps(args) if not isinstance(args, str) else args},)

    def test_pass(self):
        ok, _ = grade_tool_call(self.call("convert_currency",
                                          {"amount": "250", "from_currency": "usd", "to_currency": "EUR"}),
                                "convert_currency",
                                {"amount": 250, "from_currency": "USD", "to_currency": "EUR"})
        self.assertTrue(ok)

    def test_failures(self):
        self.assertFalse(grade_tool_call((), "get_weather", {})[0])
        self.assertFalse(grade_tool_call(self.call("get_stock_price", {}), "get_weather", {})[0])
        self.assertFalse(grade_tool_call(self.call("get_weather", "{city: x"), "get_weather", {})[0])
        self.assertFalse(grade_tool_call(self.call("get_weather", {"city": "Porto"}),
                                         "get_weather", {"city": "Lisbon"})[0])
        self.assertFalse(grade_tool_call(self.call("send_email", {"to": "a@b"}),
                                         "send_email", {"to": "a@b", "body": None})[0])

    def test_cases_reference_known_tools(self):
        names = {t["function"]["name"] for t in TOOLS}
        self.assertEqual(len(CASES), 30)
        for _, name, args in CASES:
            self.assertIn(name, names)
            props = next(t for t in TOOLS if t["function"]["name"] == name)["function"]["parameters"]["properties"]
            for key in args:
                self.assertIn(key, props)


class Data(unittest.TestCase):
    def test_gsm8k_subset(self):
        rows = load_gsm8k()
        self.assertEqual(len(rows), 250)
        self.assertEqual(len({r["id"] for r in rows}), 250)
        for r in rows:
            float(r["answer"])


class Templates(unittest.TestCase):
    def test_render(self):
        cfg = load_config(Path(__file__).resolve().parent / "engines.json")
        cmd = render_cmd(cfg, "llamacpp-mtp", "ud-iq1_s", 8, 17)
        self.assertIn("17", cmd)
        self.assertIn("draft-mtp", cmd)
        pal = render_cmd(cfg, "palito", "ud-iq1_s", 12, None)
        margin = int(cfg["engines"]["palito"].get("cap_margin_mib", 0))
        self.assertIn(f"{12288 - margin}MiB", pal)
        for c in (cmd, pal):
            self.assertFalse(any("{" in part for part in c), c)

    def test_palito_extra_args_and_fixed_width(self):
        cfg = load_config(Path(__file__).resolve().parent / "engines.json")
        extra = palito_extra_args(fixed_width=3)
        self.assertEqual(extra, ["--draft-adaptive", "off", "--draft-tokens", "3"])
        cmd = render_cmd(cfg, "palito-mtp", "ad-iq3_s", 12, None, extra_args=extra)
        self.assertEqual(cmd[-4:], ["--draft-adaptive", "off", "--draft-tokens", "3"])
        # Non-palito engines must ignore palito_extra_args
        lcmd = render_cmd(cfg, "llamacpp-mtp", "ud-iq1_s", 8, 17, extra_args=extra)
        self.assertNotIn("--draft-adaptive", lcmd)
        # Raw string splitting
        raw = palito_extra_args(raw="--draft-adaptive off --draft-tokens 2 --foo bar")
        self.assertEqual(raw, ["--draft-adaptive", "off", "--draft-tokens", "2", "--foo", "bar"])
        # Validation
        with self.assertRaises(ValueError):
            palito_extra_args(fixed_width=0)
        with self.assertRaises(ValueError):
            palito_extra_args(fixed_width=8)

    def test_parse_args_new_flags(self):
        args = parse_args([
            "--engines", "palito-mtp",
            "--fixed-width", "3",
            "--palito-extra-args=--foo bar",
            "--ab", "/tmp/a", "/tmp/b",
            "--ab-rounds", "2",
            "--warmup",
        ])
        self.assertEqual(args.fixed_width, 3)
        self.assertEqual(args.palito_extra_args, "--foo bar")
        self.assertEqual(args.ab, ["/tmp/a", "/tmp/b"])
        self.assertEqual(args.ab_rounds, 2)
        self.assertTrue(args.warmup)
        self.assertFalse(parse_args([]).warmup)


class StatsAndAB(unittest.TestCase):
    def test_summarize_samples(self):
        st = summarize_samples([100.0, None, 110.0, 120.0])
        self.assertEqual(st["n"], 3)
        self.assertAlmostEqual(st["median"], 110.0)
        self.assertAlmostEqual(st["mean"], 110.0)
        self.assertAlmostEqual(st["min"], 100.0)
        self.assertAlmostEqual(st["max"], 120.0)
        self.assertAlmostEqual(st["stdev"], 10.0)
        single = summarize_samples([250.0])
        self.assertEqual(single["n"], 1)
        self.assertEqual(single["stdev"], 0.0)
        self.assertIsNone(summarize_samples([None, None]))

    def test_repeat_means(self):
        per_prompt = [
            {"prompt": "code", "decode_tok_s_runs": [200.0, 210.0]},
            {"prompt": "math", "decode_tok_s_runs": [300.0, 310.0]},
        ]
        self.assertEqual(repeat_means(per_prompt), [250.0, 260.0])

    def test_ab_schedule_and_cfg_override(self):
        sched = ab_schedule("/a", "/b", rounds=1)
        self.assertEqual(sched, [("A", "A1", "/a"), ("B", "B1", "/b"),
                                 ("B", "B2", "/b"), ("A", "A2", "/a")])
        sched2 = ab_schedule("/a", "/b", rounds=2)
        self.assertEqual([t for _, t, _ in sched2], ["A1", "B1", "B2", "A2", "A3", "B3", "B4", "A4"])
        with self.assertRaises(ValueError):
            ab_schedule("/a", "/b", rounds=0)
        cfg = {"paths": {"palito_bin": "orig"}}
        cfg2 = cfg_with_palito_bin(cfg, "/new")
        self.assertEqual(cfg["paths"]["palito_bin"], "orig")
        self.assertEqual(cfg2["paths"]["palito_bin"], "/new")

    def test_compute_ab_stats(self):
        # Identical distributions -> 0% delta
        same = compute_ab_stats([250.0, 254.0], [250.0, 254.0])
        self.assertAlmostEqual(same["delta_pct"], 0.0)
        self.assertEqual(same["df"], 2)
        self.assertAlmostEqual(same["t_crit"], 4.303)
        self.assertTrue(same["within_noise"])
        self.assertAlmostEqual(same["half_range_pct"], 2.0 / 252.0 * 100.0)
        # Strong signal (+10% with tiny noise)
        sig = compute_ab_stats([200.0, 200.2], [220.0, 220.2])
        self.assertAlmostEqual(sig["delta_pct"], 10.0, places=1)
        self.assertFalse(sig["within_noise"])
        self.assertGreater(sig["snr"], 10.0)
        self.assertIsNone(compute_ab_stats([], [1.0]))

    def test_student_t_thresholds(self):
        self.assertIsNone(student_t_crit(0))
        self.assertAlmostEqual(student_t_crit(1), 12.706)
        self.assertAlmostEqual(student_t_crit(2), 4.303)
        self.assertAlmostEqual(student_t_crit(6), 2.447)
        self.assertAlmostEqual(student_t_crit(30), 2.042)
        self.assertAlmostEqual(student_t_crit(31), 1.96)
        self.assertAlmostEqual(student_t_crit(200), 1.96)

        # df=1 (n_a=2, n_b=1): a_sd=sqrt(2), se=sqrt(2*(1/2+1))=sqrt(3)
        # diff=10 -> t=10/sqrt(3)=5.77 (exceeds 2.0, still < 12.706)
        df1 = compute_ab_stats([99.0, 101.0], [110.0])
        self.assertEqual(df1["df"], 1)
        self.assertAlmostEqual(df1["t_crit"], 12.706)
        self.assertGreater(df1["snr"], 2.0)
        self.assertLess(df1["snr"], 12.706)
        self.assertTrue(df1["within_noise"])

        # df=2 (n_a=2, n_b=2): a_sd=b_sd=sqrt(2), se=sqrt(2*(1/2+1/2))=sqrt(2)
        # diff=4.2 -> t=4.2/sqrt(2)=2.97 (exceeds old 2.0, still < 4.303)
        df2_noise = compute_ab_stats([99.0, 101.0], [103.2, 105.2])
        self.assertEqual(df2_noise["df"], 2)
        self.assertAlmostEqual(df2_noise["t_crit"], 4.303)
        self.assertTrue(df2_noise["within_noise"])

        # df=2 with diff=7.0 -> t=7.0/sqrt(2)=4.95 (> 4.303) -> signal
        df2_sig = compute_ab_stats([99.0, 101.0], [106.0, 108.0])
        self.assertFalse(df2_sig["within_noise"])
        self.assertGreater(df2_sig["snr"], 4.303)

        # df=6 (n_a=4, n_b=4): sd=1.0, se=sqrt(1*(1/4+1/4))=sqrt(0.5)
        # diff=1.6 -> t=2.26 (< 2.447) -> noise; diff=2.0 -> t=2.83 (> 2.447) -> signal
        base4 = [99.0, 99.0, 101.0, 101.0]  # var=4/3
        df6_noise = compute_ab_stats(base4, [x + 1.8 for x in base4])
        self.assertEqual(df6_noise["df"], 6)
        self.assertAlmostEqual(df6_noise["t_crit"], 2.447)
        self.assertGreater(df6_noise["snr"], 2.0)
        self.assertTrue(df6_noise["within_noise"])
        df6_sig = compute_ab_stats(base4, [x + 2.2 for x in base4])
        self.assertFalse(df6_sig["within_noise"])

        # df=0 (n_a=1, n_b=1): cannot compute SE -> within_noise=None
        df0 = compute_ab_stats([250.0], [260.0])
        self.assertEqual(df0["df"], 0)
        self.assertIsNone(df0["t_crit"])
        self.assertIsNone(df0["within_noise"])

    def test_zero_variance_ab_verdict(self):
        equal = compute_ab_stats([250.0, 250.0], [250.0, 250.0])
        self.assertEqual(equal["noise_pct"], 0.0)
        self.assertEqual(equal["snr"], 0.0)
        self.assertTrue(equal["within_noise"])

        diff = compute_ab_stats([250.0, 250.0], [255.0, 255.0])
        self.assertEqual(diff["noise_pct"], 0.0)
        self.assertIsNone(diff["snr"])
        self.assertFalse(diff["within_noise"])

        zeros = compute_ab_stats([0.0, 0.0], [0.0, 0.0])
        self.assertIsNone(zeros["within_noise"])

    def test_format_ab_summary_t_df_zero_var_and_empty_cell(self):
        cell_empty = summarize_ab_cell("palito-mtp", "ad-iq3_s", 12,
                                       [{"status": "ok", "c1": {"decode_tok_s_mean": 250.0}}],
                                       [{"status": "error", "error": "boom"}])
        self.assertEqual(cell_empty["n_a"], 1)
        self.assertEqual(cell_empty["n_b"], 0)
        self.assertEqual(cell_empty["metrics"], {})

        cell_sig = {
            "engine": "palito-mtp", "model": "ad-iq3_s", "cap_gib": 16,
            "n_a": 2, "n_b": 2,
            "metrics": {
                "c1": compute_ab_stats([99.0, 101.0], [106.0, 108.0]),
                "c1:zero": compute_ab_stats([250.0, 250.0], [255.0, 255.0]),
                "c1:same": compute_ab_stats([250.0, 250.0], [250.0, 250.0]),
            },
        }
        txt = format_ab_summary({"bin_a": "/a", "bin_b": "/b", "rounds": 1,
                                 "warmup": True, "cells": [cell_empty, cell_sig]})
        self.assertIn("(no comparable runs: n_a=1, n_b=0)", txt)
        self.assertIn("signal t=4.9 (df=2)", txt)
        self.assertIn("signal t=inf (df=2)", txt)
        self.assertIn("| noise |", txt)
        self.assertNotIn("σ", txt)
        self.assertIn("warmup = per-prompt (unrecorded)", txt)
        self.assertIn("df=2", txt)
        self.assertIn("--ab-rounds 2", txt)

        txt_r2 = format_ab_summary({"bin_a": "/a", "bin_b": "/b", "rounds": 2, "cells": [cell_sig]})
        self.assertNotIn("note: ABBA x1", txt_r2)

    def test_run_c1_warmup_per_prompt(self):
        class FakeResp:
            def __init__(self, tok_s):
                self.tok_s = tok_s

            def to_json(self):
                return {"completion_tokens": 512, "decode_tok_s": self.tok_s}

        calls = []

        def fake_one(_base_url, prompt, _thinking):
            name = next(n for n, p in C1_PROMPTS if p == prompt)
            calls.append(name)
            idx = calls.count(name)
            # First call is cold (100.0), subsequent calls are warm (250.0 + idx)
            return FakeResp(100.0 if idx == 1 else 250.0 + idx)

        with mock.patch.object(workloads, "_one", side_effect=fake_one):
            res_cold = run_c1("http://unused", thinking=True, repeats=3, warmup_per_prompt=False)
        self.assertEqual(len(calls), len(C1_PROMPTS) * 3)
        self.assertFalse(res_cold["warmup_per_prompt"])
        for row in res_cold["per_prompt"]:
            self.assertEqual(row["decode_tok_s_runs"], [100.0, 252.0, 253.0])

        calls.clear()
        with mock.patch.object(workloads, "_one", side_effect=fake_one):
            res_warm = run_c1("http://unused", thinking=True, repeats=3, warmup_per_prompt=True)
        self.assertEqual(len(calls), len(C1_PROMPTS) * 4)
        self.assertTrue(res_warm["warmup_per_prompt"])
        # Warmup ran immediately before each prompt's 3 repeats
        expected_order = [n for n, _ in C1_PROMPTS for _ in range(4)]
        self.assertEqual(calls, expected_order)
        for row in res_warm["per_prompt"]:
            self.assertEqual(row["decode_tok_s_runs"], [252.0, 253.0, 254.0])
            self.assertEqual(len(row["runs"]), 3)
        self.assertAlmostEqual(res_warm["decode_tok_s_mean"], 253.0)

    def test_extract_format_and_legacy_plot_summary(self):
        cell_a = {
            "engine": "palito-mtp", "model": "ad-iq3_s", "cap_gib": 12,
            "status": "ok", "vram_peak_mib": 12000, "within_cap": True,
            "loadavg_start": [2.0, 2.5, 3.0], "loadavg_end": [3.5, 2.8, 3.1],
            "c1": {
                "decode_tok_s_mean": 250.0,
                "per_prompt": [
                    {"prompt": "code", "decode_tok_s": 240.0, "decode_tok_s_runs": [238.0, 240.0, 242.0]},
                    {"prompt": "math", "decode_tok_s": 260.0, "decode_tok_s_runs": [258.0, 260.0, 262.0]},
                ],
            },
            "concurrency": [{"concurrency": 8, "aggregate_tok_s": 270.0,
                             "aggregate_tok_s_runs": [268.0, 270.0, 272.0]}],
        }
        cell_b = dict(cell_a)
        cell_b["c1"] = {
            "decode_tok_s_mean": 255.0,
            "per_prompt": [
                {"prompt": "code", "decode_tok_s": 245.0, "decode_tok_s_runs": [244.0, 245.0, 246.0]},
                {"prompt": "math", "decode_tok_s": 265.0, "decode_tok_s_runs": [264.0, 265.0, 266.0]},
            ],
        }
        metrics = extract_cell_metrics(cell_a)
        self.assertEqual(metrics["c1"], 250.0)
        self.assertEqual(metrics["c1:code"], 240.0)
        self.assertEqual(metrics["C8"], 270.0)
        text = format_cell_summary(cell_a)
        self.assertIn("loadavg=2.00/2.50/3.00 -> 3.50/2.80/3.10", text)
        self.assertIn("median=250.0", text)
        self.assertIn("stdev=2.0", text)
        ab_cell = summarize_ab_cell("palito-mtp", "ad-iq3_s", 12, [cell_a, cell_a], [cell_b, cell_b])
        ab_txt = format_ab_summary({"bin_a": "/a", "bin_b": "/b", "rounds": 1, "cells": [ab_cell]})
        self.assertIn("+2.00%", ab_txt)
        self.assertIn("signal t=inf (df=2)", ab_txt)
        # Backward-compat plot.summary on a legacy cell without *_stats or loadavg
        legacy = {
            "engine": "palito-mtp", "model": "ad-iq3_s", "cap_gib": 12,
            "status": "ok", "vram_peak_mib": 12000, "within_cap": True,
            "c1": {"decode_tok_s_mean": 250.0, "per_prompt": [
                {"prompt": "code", "decode_tok_s": 250.0, "decode_tok_s_runs": [248.0, 250.0, 252.0]},
            ]},
        }
        with tempfile.TemporaryDirectory() as td:
            md_path = plot_summary([legacy], Path(td))
            md = md_path.read_text()
            self.assertIn("250.0±2.0", md)
            rows = json.loads((Path(td) / "summary.json").read_text())
            self.assertEqual(rows[0]["c1_tok_s"], 250.0)
            self.assertAlmostEqual(rows[0]["c1_stats"]["stdev"], 2.0)


if __name__ == "__main__":
    unittest.main()


def test_ballast_leaves_exactly_the_cap_free():
    from ballast_ctl import ballast_mib
    assert ballast_mib(32607, 600, 8) == 32607 - 600 - 8192
    assert ballast_mib(32607, 600, 32) == 0


def test_atomic_command_gets_the_pack_name():
    from servers import load_config, render_cmd
    cfg = load_config(Path(__file__).resolve().parent / "engines.json")
    cmd = render_cmd(cfg, "atomic", "ud-iq1_s", 8, None)
    assert cmd[cmd.index("--pack") + 1] == "ud-iq1_s"
    assert cmd[cmd.index("--draft") + 1] == "auto"


def test_atomic_dir_follows_atomic_serve_env():
    from run_matrix import atomic_dir
    cfg = {"paths": {"atomic_dir": "/from/config"}}
    with mock.patch.dict("os.environ", {"ATOMIC_DIR": "/from/env"}):
        assert atomic_dir(cfg) == "/from/env"
    with mock.patch.dict("os.environ", {}, clear=True):
        assert atomic_dir(cfg) == "/from/config"


def test_atomic_version_prefers_tag_and_falls_back_to_rev():
    import run_matrix
    cfg = {"paths": {"atomic_dir": "/x"}}
    with mock.patch.object(run_matrix, "git_rev", return_value="abc"), \
            mock.patch.object(run_matrix, "git_describe", return_value="atomic-v1-r9"):
        assert run_matrix.atomic_version(cfg) == "atomic-v1-r9 abc"
    with mock.patch.object(run_matrix, "git_rev", return_value="abc"), \
            mock.patch.object(run_matrix, "git_describe", return_value=None):
        assert run_matrix.atomic_version(cfg) == "abc"
