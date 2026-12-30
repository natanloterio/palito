"""Print moe-ssd-bench JSON lines as a compact table."""
import json, sys
for line in open(sys.argv[1]):
    d = json.loads(line)
    print(f"RAM {d['ram']:>5} {d['matmul']} {d['draft']} hash {d['tokens_hash']}")
    for p in ("prefill", "decode"):
        x = d[p]
        print(f"  {p:7} {x['tok_per_s']:7.1f} tok/s  {x['ms_per_tok']:6.2f} ms/tok  "
              f"ssd {x['ssd_read_ms_per_tok']:5.2f} ms  handshake {x['tier_wait_ms_per_tok']-x['ssd_read_ms_per_tok']:5.3f} ms  "
              f"ram hit {x['ram_hit_pct']:4.1f}%  {x['mb_read_per_tok']:5.2f} MB/tok  rings {x['rings']}")
