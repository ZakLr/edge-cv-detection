"""Generate assets/latency.svg from the real measured benchmark numbers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "results" / "benchmark.json").read_text())

COLORS = {"pre": "#58a6ff", "infer": "#3fb950", "post": "#e3b341"}
ROWS = [("fp32", res["latency"]["fp32"]["aggregate"]),
        ("int8 (dynamic)", res["latency"]["int8"]["aggregate"])]

# px scale: longest bar (int8 total) maps to 540 px
max_total = max(r["total_ms"] for _, r in ROWS)
SCALE = 540 / max_total
BAR_H, GAP, LABEL_W = 30, 46, 108
W = LABEL_W + 540 + 170
H = 30 + len(ROWS) * (BAR_H + GAP)

parts = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'xmlns="http://www.w3.org/2000/svg">',
         '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>']
y = 30
for name, agg in ROWS:
    for i, stage in enumerate(("pre_ms", "infer_ms", "post_ms")):
        ms = agg[stage]
        wpx = max(2.0, ms * SCALE)
        x = LABEL_W + sum(max(2.0, agg[s] * SCALE)
                          for s in ("pre_ms", "infer_ms", "post_ms")[:i])
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{wpx:.1f}" '
                     f'height="{BAR_H}" fill="{COLORS[stage[:-3]]}" rx="3"/>')
    total = agg["total_ms"]
    tx = LABEL_W + 540 + 12
    parts.append(f'<text x="{tx}" y="{y + BAR_H/2 + 5}" fill="#e6edf3" '
                 f'font-family="ui-monospace, Menlo, monospace" '
                 f'font-size="14">{total:.1f} ms</text>')
    parts.append(f'<text x="{LABEL_W - 10}" y="{y + BAR_H/2 + 5}" '
                 f'fill="#8b949e" font-family="ui-monospace, Menlo, '
                 f'monospace" font-size="13" text-anchor="end">{name}</text>')
    y += BAR_H + GAP

# legend
lx = LABEL_W
for stage, c in COLORS.items():
    parts.append(f'<rect x="{lx}" y="{y - 14}" width="12" height="12" '
                 f'fill="{c}" rx="2"/>')
    parts.append(f'<text x="{lx + 18}" y="{y - 3}" fill="#8b949e" '
                 f'font-family="ui-monospace, Menlo, monospace" '
                 f'font-size="12">{stage}</text>')
    lx += 90
parts.append("</svg>")
(ROOT / "assets" / "latency.svg").write_text("\n".join(parts))
print("wrote assets/latency.svg "
      f"({res['latency']['fp32']['aggregate']['total_ms']:.1f} ms fp32 vs "
      f"{res['latency']['int8']['aggregate']['total_ms']:.1f} ms int8)")
