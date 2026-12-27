"""Measure any engine already serving an OpenAI-compatible API, with the same tests as the runner,
and add the results under a name of your choice.  Usage: python3 tools/measure.py strata_compact 8090"""
import sys
from pathlib import Path
name, port = sys.argv[1], int(sys.argv[2])
sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import runner as R

R.log(f"== measure {name} on port {port} ==")
R.record(config=name, test="load", ok=True, vram_mb=R.vram_used())
R.record(config=name, test="gen", mtp=False, tps=R.gen_speed(port))
pp, pn = R.prefill_speed(port)
R.record(config=name, test="prefill", tps=pp, prompt_n=pn)
for k in (1, 2, 3):
    R.record(config=name, test="team", mtp=False, **R.team([port] * k))
dt, dn = R.gen_deep(port)
R.record(config=name, test="gen_deep", tps=dt, context_tokens=dn)
R.record(config=name, test="sanity", mtp=False, answers=R.sanity(port))
R.log(f"   {name} done")
