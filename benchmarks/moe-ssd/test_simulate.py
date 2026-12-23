import json
import math
import tempfile
import unittest
from pathlib import Path

import simulate


class SimulateTests(unittest.TestCase):
    def test_four_access_capacity_one_hand_computed(self):
        # 4-access trace [0, 1, 0, 0] with VRAM=0, RAM capacity=1:
        # LRU: miss(0)->{0}, miss(1)->{1}, miss(0)->{0}, hit(0) => RAM hit = 1/4 = 0.25, SSD = 3/4 = 0.75
        # Decayed-freq (decay=0.95, hyst 1.05/0.05):
        #   miss(0)->{0} (score 1.0)
        #   miss(1): score[1]=1.0 < 1.05*1.0+0.05=1.10 -> blocked, RAM stays {0}
        #   hit(0), hit(0) => RAM hit = 2/4 = 0.50, SSD = 2/4 = 0.50
        records = [
            {"pos": i, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[eid]]}
            for i, eid in enumerate([0, 1, 0, 0])
        ]
        lru = simulate.simulate_records(
            records,
            vram_slots=0,
            ram_slots=1,
            policy="lru",
            expert_bytes=1_000_000,
            ssd_gbps=6.2,
        )
        self.assertEqual(lru.decode_accesses, 4)
        self.assertEqual(lru.vram_hits, 0)
        self.assertEqual(lru.ram_hits, 1)
        self.assertEqual(lru.ssd_reads, 3)
        self.assertAlmostEqual(lru.vram_hit_rate, 0.0)
        self.assertAlmostEqual(lru.ram_hit_rate, 0.25)
        self.assertAlmostEqual(lru.ssd_rate, 0.75)
        self.assertAlmostEqual(lru.ssd_mb_per_token, 0.75)
        self.assertAlmostEqual(lru.tok_s_ceiling, 6.2e9 / 750_000.0)

        df = simulate.simulate_records(
            records,
            vram_slots=0,
            ram_slots=1,
            policy="decayed-freq",
            expert_bytes=1_000_000,
            ssd_gbps=6.2,
        )
        self.assertEqual(df.decode_accesses, 4)
        self.assertEqual(df.vram_hits, 0)
        self.assertEqual(df.ram_hits, 2)
        self.assertEqual(df.ssd_reads, 2)
        self.assertAlmostEqual(df.ram_hit_rate, 0.50)
        self.assertAlmostEqual(df.ssd_rate, 0.50)
        self.assertAlmostEqual(df.ssd_mb_per_token, 0.50)
        self.assertAlmostEqual(df.tok_s_ceiling, 6.2e9 / 500_000.0)

    def test_prefill_warms_cache_but_is_excluded_from_decode_metrics(self):
        records = [
            {"pos": 0, "kind": "prefill", "tokens": 2, "committed": 2, "speculative": False, "layers": [[0, 1]]},
            {"pos": 2, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[0]]},
            {"pos": 3, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1]]},
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=0,
            ram_slots=2,
            policy="lru",
            expert_bytes=1_000_000,
            ssd_gbps=6.2,
        )
        self.assertEqual(res.decode_tokens, 2)
        self.assertEqual(res.decode_accesses, 2)
        self.assertEqual(res.ram_hits, 2)
        self.assertEqual(res.ssd_reads, 0)
        self.assertTrue(math.isinf(res.tok_s_ceiling))

    def test_verify_batch_deduplicates_experts_and_tracks_speculative_tokens(self):
        # Verify batch has 2 tokens both selecting expert 0 -> only 1 SSD read, amortized over 2 committed tokens.
        records = [
            {
                "pos": 10,
                "kind": "verify",
                "tokens": 2,
                "committed": 2,
                "accepted": 1,
                "drafts": 1,
                "speculative": True,
                "layers": [[0, 0]],
            }
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=0,
            ram_slots=0,
            policy="lru",
            expert_bytes=2_000_000,
            ssd_gbps=6.2,
        )
        self.assertEqual(res.decode_tokens, 2)
        self.assertEqual(res.speculative_accepted_tokens, 1)
        self.assertEqual(res.speculative_proposed_tokens, 1)
        self.assertEqual(res.ssd_reads, 1)
        self.assertAlmostEqual(res.ssd_mb_per_token, 1.0)
        self.assertAlmostEqual(res.tok_s_ceiling, 6200.0)

    def test_vram_tier_on_top_of_ram_and_ssd(self):
        # 1 layer, vram_slots=1, ram_slots=1.
        # Prefill warms expert 0 (hot, score=4) and expert 1 (score=1).
        # After prefill rebalance, expert 0 is promoted into VRAM and expert 1 stays in RAM.
        # Decode accesses [0, 1, 2]: 0->VRAM hit, 1->RAM hit, 2->SSD miss.
        records = [
            {"pos": 0, "kind": "prefill", "tokens": 4, "committed": 4, "speculative": False, "layers": [[0, 0, 0, 0, 1]]},
            {"pos": 4, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[0]]},
            {"pos": 5, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1]]},
            {"pos": 6, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[2]]},
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=1,
            ram_slots=1,
            policy="lru",
            expert_bytes=1_000_000,
            ssd_gbps=6.2,
        )
        self.assertEqual(res.vram_hits, 1)
        self.assertEqual(res.ram_hits, 1)
        self.assertEqual(res.ssd_reads, 1)
        self.assertEqual(res.vram_hits + res.ram_hits + res.ssd_reads, res.decode_accesses)

    def test_cli_reads_minimal_jsonl_file(self):
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "t.jsonl"
            lines = [
                json.dumps({"pos": i, "layers": [[eid]]})
                for i, eid in enumerate([0, 1, 0, 0])
            ]
            trace.write_text("\n".join(lines) + "\n")
            recs = simulate.load_trace(trace)
            self.assertEqual(len(recs), 4)
            res = simulate.simulate_records(recs, vram_slots=0, ram_slots=1, policy="lru")
            self.assertAlmostEqual(res.ram_hit_rate, 0.25)

    def test_mtp_draft_does_not_advance_rebalance_window(self):
        records = [
            {"pos": 0, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[0]]},
            {"pos": 1, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1, 1, 1, 1]]},
            {"pos": 2, "kind": "mtp_draft", "tokens": 1, "committed": 0, "speculative": True, "layers": [[]]},
            {"pos": 3, "kind": "mtp_draft", "tokens": 1, "committed": 0, "speculative": True, "layers": [[]]},
            {"pos": 4, "kind": "mtp_draft", "tokens": 1, "committed": 0, "speculative": True, "layers": [[]]},
            {"pos": 5, "kind": "mtp_draft", "tokens": 1, "committed": 0, "speculative": True, "layers": [[]]},
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=1,
            ram_slots=1,
            policy="lru",
            rebalance_every=4,
        )
        # Only 2 trunk tokens ran (< rebalance_every=4), so mtp_draft must not trigger rebalance.
        self.assertEqual(res.vram_promotions, 0)

    def test_cold_fill_counts_once_in_vram_score(self):
        # Record 0 cold-fills expert 0 into VRAM (count=1). Record 1 accesses expert 1 twice (count=2).
        # At rebalance (rebalance_every=2): score[0] must be 1.0 (not 1.95), so score[1]=2.0 >= 1.05*1.0+0.05=1.10
        # promotes expert 1 into VRAM.
        records = [
            {"pos": 0, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[0]]},
            {"pos": 1, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1, 1]]},
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=1,
            ram_slots=1,
            policy="lru",
            rebalance_every=2,
        )
        self.assertEqual(res.vram_promotions, 1)

    def test_vram_with_zero_ram_rates_sum_to_one(self):
        records = [
            {"pos": 0, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[0]]},
            {"pos": 1, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1, 1]]},
            {"pos": 2, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[1]]},
        ]
        res = simulate.simulate_records(
            records,
            vram_slots=1,
            ram_slots=0,
            policy="lru",
            expert_bytes=1_000_000,
            rebalance_every=2,
        )
        self.assertEqual(res.vram_promotions, 1)
        self.assertEqual(res.vram_hits, 1)
        self.assertEqual(res.ram_hits, 0)
        self.assertAlmostEqual(res.vram_hit_rate + res.ram_hit_rate + res.ssd_rate, 1.0)
        # 2 demand misses + 1 background promotion read = 3 SSD expert reads total.
        self.assertEqual(res.ssd_bytes_total, 3_000_000)


if __name__ == "__main__":
    unittest.main()
