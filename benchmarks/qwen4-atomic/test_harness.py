"""Unit tests for the graders and the command templates (no GPU, no server).

    python3 -m unittest benchmarks/qwen4-atomic/test_harness.py
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from accuracy import extract_final_number, grade_tool_call, load_gsm8k, numbers_equal  # noqa: E402
from servers import load_config, render_cmd  # noqa: E402
from tool_cases import CASES, TOOLS  # noqa: E402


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
        self.assertIn("12288MiB", pal)
        for c in (cmd, pal):
            self.assertFalse(any("{" in part for part in c), c)


if __name__ == "__main__":
    unittest.main()
