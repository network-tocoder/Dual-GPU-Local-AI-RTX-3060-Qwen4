"""Turns results/results.jsonl into results/summary.md and charts (results/*.png).
Usage: python3 report.py [--dry]"""
import json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
env = dict(l.split("=", 1) for l in (HERE / "config.env").read_text().splitlines() if "=" in l and not l.startswith("#"))
WORK = Path("/tmp/dualgpu_dry") if "--dry" in sys.argv else Path(env["WORK"].split("#")[0].strip())
RES = WORK / "results"
rows = [json.loads(l) for l in (RES / "results.jsonl").read_text().splitlines() if l.strip()]
hw = json.loads((RES / "hardware.json").read_text())
ORDER = ["single", "layer", "row", "tensor", "graph", "two_engines"]
NAMES = {"single": "one card", "layer": "two cards, layer split", "row": "two cards, row split",
         "tensor": "two cards, tensor split", "graph": "two cards, graph (tensor-parallel) split",
         "two_engines": "two engines, one per card"}
ENGINES = [("ik_", "ik_llama.cpp"), ("avalon_", "Avalon"), ("strata_", "Strata"), ("basalt_", "Basalt")]
def split(c):
    for p, e in ENGINES:
        if c.startswith(p):
            rest = c[len(p):]
            return e, {"dual": "two cards", "single": "one card", "compact": "one card, own Compact build"}.get(rest, NAMES.get(rest, rest)), rest
    return "llama.cpp", NAMES.get(c, c), c
EORDER = ["llama.cpp", "ik_llama.cpp", "Avalon", "Strata", "Basalt"]
configs = sorted({r["config"] for r in rows},
                 key=lambda c: (EORDER.index(split(c)[0]), ORDER.index(split(c)[2]) if split(c)[2] in ORDER else 9))
name = lambda c: f"{split(c)[0]}: {split(c)[1]}"
get = lambda c, test, **kw: [r for r in rows if r["config"] == c and r["test"] == test
                             and all(r.get(k) == v for k, v in kw.items())]
first = lambda lst, key: lst[-1].get(key) if lst else None
fmt = lambda v, unit="": "-" if v is None else f"{v}{unit}"

L = ["# Dual-GPU test results", ""]
L.append("**Hardware:** " + ", ".join(f"GPU{g['index']} {g['name']} ({g['vram_mb']} MB, PCIe gen {g['pcie_gen']} x{g['pcie_width']})"
                                      for g in hw["gpus"]) + f", RAM {hw.get('ram_gb')} GB")
sy = hw.get("system", {}); pt = sy.get("pcie_test", {})
L.append(f"**Model:** {Path(hw['model']).name}  ")
L.append(f"**Link between cards:** no NVLink on this card. Direct GPU-to-GPU (P2P): {pt.get('p2p_possible', 'unknown')}. "
         f"GPU0 to GPU1 copy: {pt.get('gpu0_to_gpu1_GBps', '-')} GB/s. CPU to each GPU: {pt.get('host_to_gpu_GBps', '-')} GB/s.  ")
L.append(f"**CPU:** {sy.get('cpu', '-')}  **Driver:** {sy.get('driver', '-')}  ")
L.append(f"**Agent context:** {hw['settings']['AGENT_CTX']} tokens each, {hw['settings']['GEN_TOKENS']} tokens generated per test")
L += ["", "## Does it load, and where do the experts sit?", "", "| Setup | Loads | MoE layers kept on CPU | VRAM used (MB) | Note |", "|---|---|---|---|---|"]
for c in configs:
    ld = get(c, "load")
    if ld:
        r = ld[-1]
        L.append(f"| {name(c)} | {'yes' if r['ok'] else 'no'} | {fmt(r.get('n_cpu_moe'))} | {fmt(r.get('vram_mb'))} | {r.get('reason', '')} |")

L += ["", "## Speed for one agent", "", "| Setup | Generation tok/s | With MTP drafting | Generation with long context | Prefill tok/s |", "|---|---|---|---|---|"]
for c in configs:
    g0, g1, p = first(get(c, "gen", mtp=False), "tps"), first(get(c, "gen", mtp=True), "tps"), first(get(c, "prefill"), "tps")
    gd = first(get(c, "gen_deep"), "tps")
    m = get(c, "gen", mtp=True)
    if g1 is not None and m and m[-1].get("base_tps_same_placement"):
        g1 = f"{g1} (vs {m[-1]['base_tps_same_placement']} without MTP, {m[-1]['n_cpu_moe']} expert layers on CPU)"
    if g0 is not None or p is not None:
        L.append(f"| {name(c)} | {fmt(g0)} | {fmt(g1)} | {fmt(gd)} | {fmt(p)} |")

L += ["", "## Agent team (all agents writing at the same time)", "", "| Setup | Agents | Each agent tok/s | Total tok/s | MTP |", "|---|---|---|---|---|"]
team_best = None
for c in configs:
    latest = {}
    for r in get(c, "team"):
        latest[(bool(r.get("mtp")), r["agents"])] = r
    for r in sorted(latest.values(), key=lambda r: (bool(r.get("mtp")), r["agents"])):
        if "error" in r:
            L.append(f"| {name(c)} | {r['agents']} | error | {r['error'][:60]} | {'on' if r.get('mtp') else 'off'} |"); continue
        L.append(f"| {name(c)} | {r['agents']} | {r['each_tps']} | {r['total_tps']} | {'on' if r.get('mtp') else 'off'} |")
        if r["agents"] >= 3 and (team_best is None or r["total_tps"] > team_best[1]["total_tps"]):
            team_best = (c, r)

L += ["", "## Longest context that loads (one agent, same expert placement)", "", "| Setup | F16 KV cache | Q8 KV cache |", "|---|---|---|"]
for c in configs:
    f, q = first(get(c, "context", kv="f16"), "max_ctx"), first(get(c, "context", kv="q8_0"), "max_ctx")
    if get(c, "context"):
        L.append(f"| {name(c)} | {fmt(f)} | {fmt(q)} |")

L += ["", "## Answer check (same questions, temperature 0)", "", "| Setup | Passed | MTP answers identical |", "|---|---|---|"]
for c in configs:
    s0, s1 = get(c, "sanity", mtp=False), get(c, "sanity", mtp=True)
    if s0:
        a = s0[-1]["answers"]
        L.append(f"| {name(c)} | {sum(x['pass'] for x in a)}/{len(a)} | {fmt(first(s1, 'identical_to_no_mtp'))} |")

mon = WORK / "logs" / "gpu_monitor.csv"
if mon.exists():
    import datetime
    samples = []
    for line in mon.read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            ts = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            samples.append((ts, int(p[1]), float(p[2]), float(p[3]), float(p[4])))
        except Exception:
            pass
    L += ["", "## Power and heat while testing", "", "| Setup | Avg power, all GPUs (W) | Max temp (C) | Lowest SM clock seen (MHz) |", "|---|---|---|---|"]
    for c in configs:
        ts = [r["ts"] for r in rows if r["config"] == c and "ts" in r]
        if not ts:
            continue
        win = [s for s in samples if min(ts) - 60 <= s[0] <= max(ts)]
        if win:
            per_t = defaultdict(float)
            for s_ in win:
                per_t[round(s_[0])] += s_[2]
            L.append(f"| {name(c)} | {round(sum(per_t.values()) / len(per_t))} | {max(s_[3] for s_ in win):.0f} | {min(s_[4] for s_ in win):.0f} |")

single = [(c, first(get(c, "gen", mtp=m), "tps"), m) for c in configs for m in (False, True)]
single = [x for x in single if x[1]]
ctxs = [(c, first(get(c, "context", kv=k), "max_ctx"), k) for c in configs for k in ("f16", "q8_0")]
ctxs = [x for x in ctxs if x[1]]
L += ["", "## Verdict", ""]
if single:
    b = max(single, key=lambda x: x[1]); L.append(f"- **Fastest single agent:** {name(b[0])}{' with MTP' if b[2] else ''}, {b[1]} tok/s")
if team_best:
    L.append(f"- **Best agent team (3+ agents):** {name(team_best[0])}, {team_best[1]['agents']} agents, {team_best[1]['total_tps']} tok/s total")
if ctxs:
    b = max(ctxs, key=lambda x: x[1]); L.append(f"- **Longest context:** {name(b[0])}, {b[1]} tokens with {b[2]} KV cache")
(RES / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    labels = [name(c) for c in configs if get(c, "gen")]
    cs = [c for c in configs if get(c, "gen")]
    if cs:
        fig, ax = plt.subplots(figsize=(10, 5)); x = range(len(cs))
        ax.bar([i - 0.2 for i in x], [first(get(c, "gen", mtp=False), "tps") or 0 for c in cs], 0.4, label="MTP off")
        ax.bar([i + 0.2 for i in x], [first(get(c, "gen", mtp=True), "tps") or 0 for c in cs], 0.4, label="MTP on")
        ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=15); ax.set_ylabel("tokens/s"); ax.set_title("One agent: generation speed"); ax.legend()
        fig.tight_layout(); fig.savefig(RES / "chart_single.png", dpi=150)
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in configs:
        t = [r for r in get(c, "team", mtp=False) if "total_tps" in r]
        if t:
            ax.plot([r["agents"] for r in t], [r["total_tps"] for r in t], marker="o", label=name(c))
    ax.set_xlabel("agents at the same time"); ax.set_ylabel("total tokens/s"); ax.set_title("Agent team: total speed"); ax.legend()
    fig.tight_layout(); fig.savefig(RES / "chart_team.png", dpi=150)
    print("charts written")
except Exception as e:
    print("charts skipped:", e)
