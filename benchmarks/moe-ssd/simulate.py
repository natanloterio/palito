#!/usr/bin/env python3
"""Three-tier (VRAM -> RAM -> NVMe SSD) MoE expert cache simulator.

Reads JSONL routing traces produced by `PALITO_EXPERT_TRACE=<file>` and
evaluates decode-only tier hit rates, SSD bytes read per committed decode
token, and the SSD bandwidth throughput ceiling (`ssd_gbps / bytes_per_token`).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
import heapq
import json
import math
from pathlib import Path
import sys
from typing import Any


# Qwen4-35B-A3B Q8_0 defaults (measured from GGUF & `--gpu-memory-limit 16GiB --context 8192`).
DEFAULT_EXPERT_BYTES = 3_342_336  # gate + up + down Q8_0: 3 * (2048 * 512 / 32) * 34
DEFAULT_SSD_GBPS = 6.2  # 6.2 GB/s = 6.2e9 bytes/sec
# Under 16 GiB VRAM limit and context 8192, Palito caches 4,239 experts (13.195 GiB),
# leaving 2.8049 GiB for non-expert weights, KV cache, and workspace.
DEFAULT_VRAM_OVERHEAD_GIB = (16 * (1 << 30) - 4239 * DEFAULT_EXPERT_BYTES) / (1 << 30)

# Defaults matching src/cuda/wave4_device/expert_cache.rs & qwen4exp.rs.
DEFAULT_DECAY = 0.95
DEFAULT_HYST_RATIO = 1.05
DEFAULT_HYST_MIN = 0.05
DEFAULT_REBALANCE_EVERY = 16
DEFAULT_MAX_SWAPS_PER_WINDOW = 160
PROMPT_SWAPS_MULTIPLIER = 8


@dataclass
class SimResult:
    policy: str
    tier_mode: str
    vram_slots: int
    ram_slots: int
    expert_bytes: int
    ssd_gbps: float
    n_layers: int
    prefill_batches: int
    prefill_tokens: int
    decode_batches: int
    verify_batches: int
    mtp_draft_batches: int
    decode_tokens: int
    non_speculative_tokens: int
    speculative_accepted_tokens: int
    speculative_proposed_tokens: int
    speculative_rejected_tokens: int
    decode_accesses: int
    vram_hits: int
    ram_hits: int
    ssd_reads: int
    ssd_demand_misses: int
    ssd_promo_reads: int
    vram_promotions: int
    vram_hit_rate: float
    ram_hit_rate: float
    ssd_rate: float
    ssd_bytes_total: int
    ssd_bytes_per_token: float
    ssd_mb_per_token: float
    tok_s_ceiling: float


def load_trace(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
            if "layers" not in rec or "pos" not in rec:
                raise ValueError(f"{path}:{line_no}: missing 'pos' or 'layers'")
            records.append(rec)
    return records


def gib_to_slots(gib: float, expert_bytes: int) -> int:
    if gib <= 0.0 or expert_bytes <= 0:
        return 0
    return int((gib * (1 << 30)) // expert_bytes)


def vram_gib_to_slots(vram_gib: float, overhead_gib: float, expert_bytes: int) -> int:
    if vram_gib <= 0.0:
        return 0
    usable = max(0.0, vram_gib - overhead_gib)
    return gib_to_slots(usable, expert_bytes)


class _RamLru:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: OrderedDict[tuple[int, int], None] = OrderedDict()

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def touch(self, key: tuple[int, int], count: int = 1) -> None:
        if key in self._items:
            self._items.move_to_end(key)

    def on_miss(self, key: tuple[int, int], count: int = 1) -> bool:
        if self.capacity <= 0:
            return False
        if key in self._items:
            self._items.move_to_end(key)
            return True
        if len(self._items) >= self.capacity:
            self._items.popitem(last=False)
        self._items[key] = None
        return True

    def insert_demoted(self, key: tuple[int, int]) -> None:
        if self.capacity <= 0:
            return
        if key in self._items:
            self._items.move_to_end(key)
            return
        if len(self._items) >= self.capacity:
            self._items.popitem(last=False)
        self._items[key] = None

    def remove(self, key: tuple[int, int]) -> None:
        self._items.pop(key, None)

    def on_decay_window(self) -> None:
        pass


class _RamDecayedFreq:
    """Global decayed-frequency EWMA RAM tier (decay=0.95, hysteresis as in expert_cache.rs).

    Uses a monotonic global `scale` multiplier (`true_score = raw_score / scale`)
    plus a lazy min-heap for O(log N) exact victim selection.
    """

    def __init__(
        self,
        capacity: int,
        decay: float = DEFAULT_DECAY,
        hyst_ratio: float = DEFAULT_HYST_RATIO,
        hyst_min: float = DEFAULT_HYST_MIN,
    ) -> None:
        self.capacity = capacity
        self.decay = decay
        self.hyst_ratio = hyst_ratio
        self.hyst_min = hyst_min
        self._resident: set[tuple[int, int]] = set()
        self._raw_score: dict[tuple[int, int], float] = {}
        self._last_used: dict[tuple[int, int], int] = {}
        self._heap: list[tuple[float, int, tuple[int, int]]] = []
        self._scale: float = 1.0
        self._clock: int = 0

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self._resident

    def __len__(self) -> int:
        return len(self._resident)

    def _bump(self, key: tuple[int, int], count: int) -> float:
        self._clock += 1
        new_raw = self._raw_score.get(key, 0.0) + count * self._scale
        self._raw_score[key] = new_raw
        self._last_used[key] = self._clock
        if key in self._resident:
            heapq.heappush(self._heap, (new_raw, self._clock, key))
        return new_raw

    def _peek_victim(self) -> tuple[float, tuple[int, int]] | None:
        while self._heap:
            raw, ts, k = self._heap[0]
            if k not in self._resident:
                heapq.heappop(self._heap)
                continue
            cur_raw = self._raw_score.get(k, 0.0)
            cur_ts = self._last_used.get(k, 0)
            if raw != cur_raw or ts != cur_ts:
                heapq.heappop(self._heap)
                continue
            return raw, k
        return None

    def _renormalize(self) -> None:
        inv = 1.0 / self._scale
        for k in list(self._raw_score):
            v = self._raw_score[k] * inv
            if v < 1e-12 and k not in self._resident:
                del self._raw_score[k]
                self._last_used.pop(k, None)
            else:
                self._raw_score[k] = v
        self._scale = 1.0
        self._heap = [
            (self._raw_score.get(k, 0.0), self._last_used.get(k, 0), k)
            for k in self._resident
        ]
        heapq.heapify(self._heap)

    def touch(self, key: tuple[int, int], count: int = 1) -> None:
        self._bump(key, count)

    def on_miss(self, key: tuple[int, int], count: int = 1) -> bool:
        new_raw = self._bump(key, count)
        if self.capacity <= 0:
            return False
        if key in self._resident:
            return True
        if len(self._resident) < self.capacity:
            self._resident.add(key)
            heapq.heappush(self._heap, (new_raw, self._clock, key))
            return True
        victim_info = self._peek_victim()
        if victim_info is None:
            self._resident.add(key)
            heapq.heappush(self._heap, (new_raw, self._clock, key))
            return True
        victim_raw, victim = victim_info
        if new_raw >= self.hyst_ratio * victim_raw + self.hyst_min * self._scale:
            heapq.heappop(self._heap)
            self._resident.remove(victim)
            self._resident.add(key)
            heapq.heappush(self._heap, (new_raw, self._clock, key))
            return True
        return False

    def insert_demoted(self, key: tuple[int, int]) -> None:
        if self.capacity <= 0 or key in self._resident:
            return
        self._clock += 1
        raw = self._raw_score.get(key, 0.0)
        self._last_used[key] = self._clock
        if len(self._resident) < self.capacity:
            self._resident.add(key)
            heapq.heappush(self._heap, (raw, self._clock, key))
            return
        victim_info = self._peek_victim()
        if victim_info is not None and raw >= victim_info[0]:
            heapq.heappop(self._heap)
            self._resident.remove(victim_info[1])
            self._resident.add(key)
            heapq.heappush(self._heap, (raw, self._clock, key))

    def remove(self, key: tuple[int, int]) -> None:
        self._resident.discard(key)

    def on_decay_window(self) -> None:
        if self.decay <= 0.0 or self.decay >= 1.0:
            return
        self._scale /= self.decay
        if self._scale > 1e50:
            self._renormalize()


def simulate_records(
    records: list[dict[str, Any]],
    *,
    vram_slots: int,
    ram_slots: int,
    policy: str = "decayed-freq",
    tier_mode: str = "exclusive",
    expert_bytes: int = DEFAULT_EXPERT_BYTES,
    ssd_gbps: float = DEFAULT_SSD_GBPS,
    decay: float = DEFAULT_DECAY,
    hyst_ratio: float = DEFAULT_HYST_RATIO,
    hyst_min: float = DEFAULT_HYST_MIN,
    rebalance_every: int = DEFAULT_REBALANCE_EVERY,
    max_swaps_per_window: int = DEFAULT_MAX_SWAPS_PER_WINDOW,
) -> SimResult:
    if not records:
        raise ValueError("trace has no records")
    if policy not in ("lru", "decayed-freq"):
        raise ValueError(f"unknown policy: {policy}")
    if tier_mode not in ("exclusive", "non-inclusive"):
        raise ValueError(f"unknown tier_mode: {tier_mode}")

    n_layers = len(records[0]["layers"])
    # Cold-start uniform VRAM slot distribution across MoE layers (simplification vs
    # production `expert_cache::plan_slots_seeded` + `QWEN4_ROUTER_PRIOR`, which
    # preloads 75-133 slots/layer; uniform cold start is slightly more conservative).
    vram_cap = [0] * n_layers
    if vram_slots > 0 and n_layers > 0:
        base, rem = divmod(vram_slots, n_layers)
        for l in range(n_layers):
            vram_cap[l] = base + (1 if l < rem else 0)

    vram_sets: list[set[int]] = [set() for _ in range(n_layers)]
    vram_scores: list[dict[int, float]] = [{} for _ in range(n_layers)]
    vram_window_counts: list[dict[int, int]] = [{} for _ in range(n_layers)]

    if policy == "lru":
        ram: Any = _RamLru(ram_slots)
    else:
        ram = _RamDecayedFreq(
            ram_slots, decay=decay, hyst_ratio=hyst_ratio, hyst_min=hyst_min
        )

    prefill_batches = 0
    prefill_tokens = 0
    decode_batches = 0
    verify_batches = 0
    mtp_draft_batches = 0
    decode_tokens = 0
    spec_accepted = 0
    spec_proposed = 0

    decode_accesses = 0
    vram_hits = 0
    ram_hits = 0
    ssd_demand_misses = 0
    ssd_promo_reads = 0
    vram_promotions = 0

    routed_tokens_pending = 0
    prompt_rebalance_pending = True

    def rebalance_vram(is_decode: bool) -> None:
        nonlocal vram_promotions, ssd_promo_reads, prompt_rebalance_pending, routed_tokens_pending
        routed_tokens_pending = 0
        ram.on_decay_window()

        if vram_slots <= 0:
            for l in range(n_layers):
                vram_window_counts[l].clear()
            return

        # Decay VRAM EWMA scores and add window counts (matching expert_cache.rs).
        for l in range(n_layers):
            scores = vram_scores[l]
            wcounts = vram_window_counts[l]
            for e in list(scores):
                scores[e] *= decay
            for e, c in wcounts.items():
                scores[e] = scores.get(e, 0.0) + float(c)
            wcounts.clear()

        # Phase 1: fill any still-empty VRAM slots from RAM (or SSD if ram_slots == 0).
        for l in range(n_layers):
            cap = vram_cap[l]
            if len(vram_sets[l]) >= cap:
                continue
            free_n = cap - len(vram_sets[l])
            candidates = [
                (sc, e)
                for e, sc in vram_scores[l].items()
                if e not in vram_sets[l] and sc > 0.0 and ((l, e) in ram or ram_slots == 0)
            ]
            candidates.sort(key=lambda x: (-x[0], x[1]))
            for _, e in candidates[:free_n]:
                in_ram = (l, e) in ram
                if not in_ram:
                    if is_decode:
                        ssd_promo_reads += 1
                elif tier_mode == "exclusive":
                    ram.remove((l, e))
                vram_sets[l].add(e)
                vram_promotions += 1

        # Phase 2: propose hysteresis-filtered swaps (matching propose_layer_swaps + cap_window_swaps).
        proposals: list[tuple[float, int, int, int, int]] = []
        for l in range(n_layers):
            cap = vram_cap[l]
            if cap <= 0 or len(vram_sets[l]) < cap:
                continue
            scores = vram_scores[l]
            non_res = [
                (scores[e], e)
                for e in scores
                if e not in vram_sets[l]
                and scores[e] >= hyst_min
                and ((l, e) in ram or ram_slots == 0)
            ]
            if not non_res:
                continue
            non_res.sort(key=lambda x: (-x[0], x[1]))
            res = [(scores.get(e, 0.0), e) for e in vram_sets[l]]
            res.sort(key=lambda x: (x[0], -x[1]))
            for rank, ((inc_s, inc), (vic_s, vic)) in enumerate(zip(non_res, res)):
                if inc_s < hyst_ratio * vic_s + hyst_min:
                    break
                gain = inc_s - vic_s
                proposals.append((-gain, rank, l, inc, vic))

        max_swaps = (
            max_swaps_per_window * PROMPT_SWAPS_MULTIPLIER
            if prompt_rebalance_pending
            else max_swaps_per_window
        )
        prompt_rebalance_pending = False
        if proposals:
            proposals.sort()
            for _, _, l, inc, vic in proposals[:max_swaps]:
                if inc in vram_sets[l] or vic not in vram_sets[l]:
                    continue
                in_ram = (l, inc) in ram
                if not in_ram:
                    if ram_slots > 0:
                        continue
                    if is_decode:
                        ssd_promo_reads += 1
                elif tier_mode == "exclusive":
                    ram.remove((l, inc))
                vram_sets[l].remove(vic)
                vram_sets[l].add(inc)
                if tier_mode == "exclusive":
                    ram.insert_demoted((l, vic))
                vram_promotions += 1

    prev_kind: str | None = None
    for rec in records:
        kind = rec.get("kind", "decode")
        tokens = int(rec.get("tokens", 1))
        committed = int(rec.get("committed", tokens if kind != "mtp_draft" else 0))
        is_prefill = kind == "prefill"

        # Trigger prompt rebalance right at the prefill -> decode transition.
        if prev_kind == "prefill" and not is_prefill and routed_tokens_pending > 0:
            rebalance_vram(is_decode=False)

        if is_prefill:
            prefill_batches += 1
            prefill_tokens += tokens
        else:
            if kind == "decode":
                decode_batches += 1
            elif kind == "verify":
                verify_batches += 1
                spec_accepted += int(rec.get("accepted", 0))
                spec_proposed += int(rec.get("drafts", max(0, tokens - 1)))
            elif kind == "mtp_draft":
                mtp_draft_batches += 1
            decode_tokens += committed

        layers = rec["layers"]
        for l, ids in enumerate(layers):
            if not ids:
                continue
            # Count token selections per expert within this batch, preserving first-seen order.
            batch_counts: dict[int, int] = {}
            for eid in ids:
                batch_counts[eid] = batch_counts.get(eid, 0) + 1

            wcounts = vram_window_counts[l]
            vset = vram_sets[l]
            for eid, cnt in batch_counts.items():
                wcounts[eid] = wcounts.get(eid, 0) + cnt
                key = (l, eid)
                if not is_prefill:
                    decode_accesses += 1
                if eid in vset:
                    if not is_prefill:
                        vram_hits += 1
                    if tier_mode == "exclusive":
                        ram.touch(key, cnt)
                elif key in ram:
                    if not is_prefill:
                        ram_hits += 1
                    ram.touch(key, cnt)
                else:
                    if not is_prefill:
                        ssd_demand_misses += 1
                    if len(vset) < vram_cap[l]:
                        vset.add(eid)
                        if tier_mode == "non-inclusive":
                            ram.on_miss(key, cnt)
                        else:
                            ram.touch(key, cnt)
                    else:
                        ram.on_miss(key, cnt)

        if kind != "mtp_draft":
            routed_tokens_pending += tokens
            if routed_tokens_pending >= rebalance_every:
                rebalance_vram(is_decode=not is_prefill)
        prev_kind = kind

    total_acc = max(decode_accesses, 1)
    vram_hr = vram_hits / total_acc
    ram_hr = ram_hits / total_acc
    ssd_r = ssd_demand_misses / total_acc
    ssd_reads = ssd_demand_misses + ssd_promo_reads
    ssd_bytes_total = ssd_reads * expert_bytes
    ssd_bytes_per_token = ssd_bytes_total / decode_tokens if decode_tokens > 0 else 0.0
    ssd_mb_per_token = ssd_bytes_per_token / 1e6
    if ssd_bytes_per_token > 0.0:
        tok_s_ceiling = (ssd_gbps * 1e9) / ssd_bytes_per_token
    else:
        tok_s_ceiling = math.inf

    return SimResult(
        policy=policy,
        tier_mode=tier_mode,
        vram_slots=vram_slots,
        ram_slots=ram_slots,
        expert_bytes=expert_bytes,
        ssd_gbps=ssd_gbps,
        n_layers=n_layers,
        prefill_batches=prefill_batches,
        prefill_tokens=prefill_tokens,
        decode_batches=decode_batches,
        verify_batches=verify_batches,
        mtp_draft_batches=mtp_draft_batches,
        decode_tokens=decode_tokens,
        non_speculative_tokens=max(0, decode_tokens - spec_accepted),
        speculative_accepted_tokens=spec_accepted,
        speculative_proposed_tokens=spec_proposed,
        speculative_rejected_tokens=max(0, spec_proposed - spec_accepted),
        decode_accesses=decode_accesses,
        vram_hits=vram_hits,
        ram_hits=ram_hits,
        ssd_reads=ssd_reads,
        ssd_demand_misses=ssd_demand_misses,
        ssd_promo_reads=ssd_promo_reads,
        vram_promotions=vram_promotions,
        vram_hit_rate=vram_hr,
        ram_hit_rate=ram_hr,
        ssd_rate=ssd_r,
        ssd_bytes_total=ssd_bytes_total,
        ssd_bytes_per_token=ssd_bytes_per_token,
        ssd_mb_per_token=ssd_mb_per_token,
        tok_s_ceiling=tok_s_ceiling,
    )


def run_self_test() -> None:
    """Hand-computed 4-access capacity-1 self-test required by Task 1 Step 3."""
    trace = [
        {"pos": i, "kind": "decode", "tokens": 1, "committed": 1, "speculative": False, "layers": [[eid]]}
        for i, eid in enumerate([0, 1, 0, 0])
    ]
    lru = simulate_records(trace, vram_slots=0, ram_slots=1, policy="lru", expert_bytes=1_000_000, ssd_gbps=6.2)
    assert math.isclose(lru.ram_hit_rate, 0.25), f"expected LRU hit rate 0.25, got {lru.ram_hit_rate}"
    assert math.isclose(lru.ssd_rate, 0.75), f"expected LRU SSD rate 0.75, got {lru.ssd_rate}"

    df = simulate_records(trace, vram_slots=0, ram_slots=1, policy="decayed-freq", expert_bytes=1_000_000, ssd_gbps=6.2)
    assert math.isclose(df.ram_hit_rate, 0.50), f"expected decayed-freq hit rate 0.50, got {df.ram_hit_rate}"
    assert math.isclose(df.ssd_rate, 0.50), f"expected decayed-freq SSD rate 0.50, got {df.ssd_rate}"

    print(
        f"self-test OK: 4-access cap=1 [0,1,0,0] -> "
        f"LRU RAM hit={lru.ram_hit_rate*100:.1f}% (1/4), "
        f"decayed-freq RAM hit={df.ram_hit_rate*100:.1f}% (2/4)"
    )


def _fmt_ceiling(v: float) -> str:
    return "inf (0 SSD B/tok)" if math.isinf(v) else f"{v:.2f} tok/s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Three-tier VRAM/RAM/SSD MoE expert cache simulator")
    parser.add_argument("--trace", type=Path, help="Path to JSONL trace from PALITO_EXPERT_TRACE")
    parser.add_argument("--vram-gib", type=float, default=16.0, help="VRAM limit in GiB (default: 16)")
    parser.add_argument("--ram-gib", type=float, default=16.0, help="RAM expert tier budget in GiB (default: 16)")
    parser.add_argument(
        "--policy",
        choices=["both", "lru", "decayed-freq"],
        default="both",
        help="RAM eviction policy to simulate (default: both)",
    )
    parser.add_argument(
        "--tier-mode",
        choices=["exclusive", "non-inclusive"],
        default="exclusive",
        help="VRAM/RAM tier relationship (default: exclusive)",
    )
    parser.add_argument(
        "--vram-overhead-gib",
        type=float,
        default=DEFAULT_VRAM_OVERHEAD_GIB,
        help="Non-expert VRAM overhead in GiB subtracted from --vram-gib (default: 2.8049 for Qwen4-35B-A3B ctx=8192)",
    )
    parser.add_argument("--expert-bytes", type=int, default=DEFAULT_EXPERT_BYTES, help="Bytes per expert across gate+up+down")
    parser.add_argument("--ssd-gbps", type=float, default=DEFAULT_SSD_GBPS, help="Measured SSD sequential/read speed in GB/s (decimal)")
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY, help="EWMA decay factor (default: 0.95)")
    parser.add_argument("--rebalance-every", type=int, default=DEFAULT_REBALANCE_EVERY, help="Tokens per decay/rebalance window (default: 16)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--self-test", action="store_true", help="Run built-in 4-access capacity-1 self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        if args.trace is None:
            return 0

    if args.trace is None:
        parser.error("--trace is required unless --self-test is given")

    records = load_trace(args.trace)
    vram_slots = vram_gib_to_slots(args.vram_gib, args.vram_overhead_gib, args.expert_bytes)
    ram_slots = gib_to_slots(args.ram_gib, args.expert_bytes)
    policies = ["lru", "decayed-freq"] if args.policy == "both" else [args.policy]

    results = [
        simulate_records(
            records,
            vram_slots=vram_slots,
            ram_slots=ram_slots,
            policy=p,
            tier_mode=args.tier_mode,
            expert_bytes=args.expert_bytes,
            ssd_gbps=args.ssd_gbps,
            decay=args.decay,
            rebalance_every=args.rebalance_every,
        )
        for p in policies
    ]

    if args.json:
        payload = [
            {
                **asdict(r),
                "tok_s_ceiling": None if math.isinf(r.tok_s_ceiling) else r.tok_s_ceiling,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    r0 = results[0]
    spec_pct = (100.0 * r0.speculative_accepted_tokens / r0.decode_tokens) if r0.decode_tokens else 0.0
    print(f"Trace: {args.trace} ({r0.n_layers} MoE layers, mode={r0.tier_mode})")
    print(
        f"Prefill (cache warmup only): {r0.prefill_batches} batches, {r0.prefill_tokens} tokens"
    )
    print(
        f"Decode (measured): {r0.decode_tokens} tokens "
        f"({r0.non_speculative_tokens} non-speculative, "
        f"{r0.speculative_accepted_tokens} speculative accepted / {r0.speculative_proposed_tokens} proposed "
        f"[{spec_pct:.1f}% of decode tokens], "
        f"{r0.decode_batches} decode + {r0.verify_batches} verify + {r0.mtp_draft_batches} mtp_draft batches)"
    )
    print(
        f"Tiers: VRAM={args.vram_gib:g} GiB ({r0.vram_slots} slots), "
        f"RAM={args.ram_gib:g} GiB ({r0.ram_slots} slots), "
        f"SSD={args.ssd_gbps:g} GB/s, expert={r0.expert_bytes:,} B"
    )
    print(
        f"{'Policy':<14} {'VRAM hit':>9} {'RAM hit':>9} {'SSD miss':>9} "
        f"{'SSD MB/tok':>11} {'Ceiling':>16}"
    )
    for r in results:
        print(
            f"{r.policy:<14} {r.vram_hit_rate*100:8.2f}% {r.ram_hit_rate*100:8.2f}% "
            f"{r.ssd_rate*100:8.2f}% {r.ssd_mb_per_token:10.2f} {_fmt_ceiling(r.tok_s_ceiling):>16}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
