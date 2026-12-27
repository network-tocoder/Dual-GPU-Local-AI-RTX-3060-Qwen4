"""Unattended dual-GPU test matrix for llama.cpp (+ optional engine hooks).

Every result is appended to results/results.jsonl as one JSON object per line.
A config that fails to load is recorded as a result too ("did not fit"), never a crash.

  python3 runner.py --model /path/model.gguf --server /path/llama-server
  python3 runner.py --dry            # rehearsal with a mock server, no GPU needed
"""
import argparse, json, os, re, shlex, signal, statistics, subprocess, sys, threading, time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_env(path):
    cfg = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"')
    return cfg


ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--server"); ap.add_argument("--dry", action="store_true")
ap.add_argument("--only", help="comma list of configs to run, e.g. single,layer")
ap.add_argument("--prefix", default="", help="label for another llama.cpp-style engine, e.g. ik_")
A = ap.parse_args()
C = load_env(HERE / "config.env")
WORK = Path(C["WORK"]) if not A.dry else Path("/tmp/dualgpu_dry")
RES, LOGS = WORK / "results", WORK / "logs"
for d in (RES, LOGS):
    d.mkdir(parents=True, exist_ok=True)
AGENT_CTX, GEN, PREFILL = int(C["AGENT_CTX"]), int(C["GEN_TOKENS"]), int(C["PREFILL_TOKENS"])
LADDER = [int(x) for x in C["CTX_LADDER"].split()]
TIMEOUT = 60 if A.dry else int(C["SERVER_TIMEOUT"])
SERVER = [sys.executable, str(HERE / "tools" / "mock_server.py")] if A.dry else [A.server]
MODEL = A.model or "mock.gguf"
NCMOE_STEPS = [0, 6, 12, 18, 24, 32, 40]
QUICK = C.get("PROFILE", "quick") == "quick"
DEEP = {"single", "layer"}   # setups that get the slow tests in the quick profile
T0 = time.time()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{int(time.time() - T0)}s] {msg}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a") as f:
        f.write(line + "\n")


def record(**kw):
    if A.prefix and "config" in kw and not kw["config"].startswith(A.prefix):
        kw["config"] = A.prefix + kw["config"]
    kw["t"] = round(time.time() - T0); kw["ts"] = round(time.time(), 1)
    with open(RES / "results.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")


# ---------------- hardware ----------------
def gpu_info():
    if A.dry:
        return [{"index": i, "name": "NVIDIA GeForce RTX 3060", "vram_mb": 12288, "pcie_gen": 4, "pcie_width": w}
                for i, w in ((0, 16), (1, 8))]
    q = "index,name,memory.total,pcie.link.gen.max,pcie.link.width.max"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.strip().splitlines():
        i, name, mem, gen, width = [x.strip() for x in line.split(",")]
        gpus.append({"index": int(i), "name": name, "vram_mb": int(float(mem)),
                     "pcie_gen": gen, "pcie_width": width})
    return gpus


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def system_info():
    if A.dry:
        return {"driver": "dry", "topology": "GPU0 GPU1 PHB", "p2p_read": "OK", "cpu": "dry",
                "pcie_test": {"host_to_gpu_GBps": [12.1, 6.2], "p2p_possible": False, "gpu0_to_gpu1_GBps": 5.8}}
    info = {"driver": sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[0],
            "topology": sh(["nvidia-smi", "topo", "-m"]),
            "p2p_read": sh(["nvidia-smi", "topo", "-p2p", "r"]),
            "cpu": " ".join(l.split(":", 1)[1].strip() for l in sh(["lscpu"]).splitlines()
                            if l.startswith(("Model name", "Socket(s)", "CPU(s):"))),
            "llama_cpp": sh([A.server, "--version"])[-300:]}
    r = sh([sys.executable, str(HERE / "tools" / "pcie_check.py")])
    try:
        info["pcie_test"] = json.loads(r.splitlines()[-1])
    except Exception:
        info["pcie_test"] = {"skipped": r[-200:]}
    return info


def start_monitor():
    """Samples power, temperature, clocks, utilisation and live PCIe link every second for the whole run."""
    if A.dry:
        return None
    q = ("timestamp,index,power.draw,temperature.gpu,clocks.sm,utilization.gpu,memory.used,"
         "pcie.link.gen.current,pcie.link.width.current")
    return subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-l", "1"],
                            stdout=open(LOGS / "gpu_monitor.csv", "w"), stderr=subprocess.DEVNULL)


def vram_used():
    if A.dry:
        return [9000, 8800]
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [int(float(x)) for x in out.split()]


def ram_gb():
    try:
        kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))
        return round(kb / 1048576, 1)
    except Exception:
        return None


# ---------------- server control ----------------
HELP = ""


def supported(flag):
    return A.dry or re.search(rf"(^|[\s,]){re.escape(flag)}([\s,=]|$)", HELP, re.M) is not None


def clean_args(args):
    """Drop flags this llama.cpp build does not know, so an unknown flag never stops the run."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        has_val = i + 1 < len(args) and not args[i + 1].startswith("-")
        if a.startswith("-") and not supported(a):
            log(f"  (flag {a} not supported by this build, skipped)")
            i += 2 if has_val else 1
            continue
        out.append(a)
        if has_val:
            out.append(args[i + 1]); i += 1
        i += 1
    return out


class Server:
    def __init__(self, name, gpus, port, args):
        self.name, self.gpus, self.port = name, gpus, port
        self.args = clean_args(args)
        self.logp = LOGS / f"server_{A.prefix}{name}_{port}.log"
        self.proc = None

    def start(self):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.gpus}
        cmd = SERVER + ["-m", MODEL, "--host", "127.0.0.1", "--port", str(self.port)] + self.args
        self.logf = open(self.logp, "w")
        self.logf.write(" ".join(shlex.quote(c) for c in cmd) + "\n\n"); self.logf.flush()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        end = time.time() + TIMEOUT
        while time.time() < end:
            if self.proc.poll() is not None:
                return False, self.fail_reason()
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3).status == 200:
                    return True, "ok"
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        return False, "timed out while loading"

    def fail_reason(self):
        tail = self.logp.read_text(errors="replace")[-4000:].lower()
        if "out of memory" in tail or "failed to allocate" in tail or "cudamalloc" in tail:
            return "did not fit (out of memory)"
        if "invalid argument" in tail or "unknown" in tail or "error: " in tail:
            return "failed to start: " + tail.strip().splitlines()[-1][:160]
        return "server exited"

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(30)
            except Exception:
                os.killpg(self.proc.pid, signal.SIGKILL)
        time.sleep(1 if A.dry else 5)


# ---------------- probes ----------------
CODE_PROMPT = ("Write a complete Python module for a small task queue: add tasks with priorities, run them "
               "in worker threads, retry failures with backoff, and print a summary. Code only.")
FILLER = ("def handler_{i}(event, ctx):\n    data = parse(event['body'])\n    if not data.get('id'):\n"
          "        raise ValueError('missing id {i}')\n    return store.save(data, retries={i})\n\n")
SANITY = [
    ("What is 17 times 23? Reply with the number only.", lambda s: "391" in s),
    ("What does this print? print(sorted([3, 1, 2])[::-1]) Reply with the output only.", lambda s: "[3, 2, 1]" in s),
    ("Reply with only the Python keyword used to define a function.", lambda s: "def" in s.lower()),
    ("What is the capital of Japan? One word.", lambda s: "tokyo" in s.lower()),
    ("Reverse the string 'agent' and reply with the result only.", lambda s: "tnega" in s.lower()),
]


def chat(port, content, max_tokens, ignore_eos=False, timeout=300):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "cache_prompt": False}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    wall = time.time() - t
    tm = r.get("timings") or {}
    n = tm.get("predicted_n") or (r.get("usage") or {}).get("completion_tokens") or 0
    return {"text": r["choices"][0]["message"].get("content") or "",
            "gen_tps": tm.get("predicted_per_second") or (n / wall if wall else 0),
            "prompt_tps": tm.get("prompt_per_second"), "prompt_n": tm.get("prompt_n"),
            "gen_n": n, "wall": wall}


def gen_speed(port, runs=2):
    chat(port, "Say ok.", 8)  # warm-up
    vals = [chat(port, CODE_PROMPT, GEN, ignore_eos=True)["gen_tps"] for _ in range(runs)]
    return round(statistics.mean(vals), 1)


def prefill_speed(port):
    text = "".join(FILLER.format(i=i) for i in range(int(PREFILL * 0.75 / 40) + 1))
    r = chat(port, "Summarise this code in one line:\n" + text, 1)
    return round(r["prompt_tps"] or 0, 1), r["prompt_n"]


def gen_deep(port, depth=24000):
    """Generation speed with a long conversation already in context, like a busy agent."""
    text = "".join(FILLER.format(i=i) for i in range(int(depth * 0.75 / 40) + 1))
    r = chat(port, "Here is a codebase:\n" + text + "\nNow write a new module for it. Code only.", 256, ignore_eos=True)
    return round(r["gen_tps"], 1), r["prompt_n"]


def team(ports):
    """One agent per entry in ports, all at once. Returns each-agent and total tok/s."""
    out, th = [], []
    def one(p):
        try:
            out.append(chat(p, CODE_PROMPT, GEN, ignore_eos=True))
        except Exception as e:
            out.append({"error": str(e)})
    t = time.time()
    for p in ports:
        th.append(threading.Thread(target=one, args=(p,))); th[-1].start()
    for x in th:
        x.join()
    wall = time.time() - t
    if any("error" in o for o in out):
        return {"agents": len(ports), "error": next(o["error"] for o in out if "error" in o)[:200]}
    return {"agents": len(ports), "each_tps": round(statistics.mean(o["gen_tps"] for o in out), 1),
            "total_tps": round(sum(o["gen_n"] for o in out) / wall, 1)}


def sanity(port):
    answers = []
    for q, ok in SANITY:
        txt = chat(port, q, 64)["text"].strip()
        answers.append({"q": q[:40], "answer": txt[:80], "pass": bool(ok(txt))})
    return answers


# ---------------- test plan ----------------
BASE = ["-ngl", "99", "-fa", "on", "-ot", "per_layer_token_embd=CPU", "--reasoning", "off",
        "--load-mode", "mmap"]
MTP = (["--spec-type", "mtp:n_max=2"] if A.prefix.startswith("ik_")      # ik_llama.cpp's name for it
       else ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
SPLITS = {
    "single": ("0", []),
    "layer": ("0,1", ["-sm", "layer", "-ts", "1,1"]),
    "row": ("0,1", ["-sm", "row", "-ts", "1,1"]),
    "tensor": ("0,1", ["-sm", "tensor", "-ts", "1,1"]),
    "graph": ("0,1", ["-sm", "graph", "-ts", "1,1"]),   # ik_llama.cpp's tensor-parallel mode
}


def team_args(extra, ncmoe, mtp=False):
    a = BASE + extra + ["-c", str(AGENT_CTX * 3), "--parallel", "3"]
    if ncmoe:
        a += ["--n-cpu-moe", str(ncmoe)]
    return a + (MTP if mtp else [])


def find_fit(name, gpus, extra):
    """Smallest number of MoE layers kept on CPU that lets the team setup load."""
    for n in NCMOE_STEPS:
        s = Server(f"{name}_fit{n}", gpus, 8080, team_args(extra, n))
        ok, why = s.start()
        if ok:
            log(f"  {name}: loads with {n} MoE layers on CPU")
            return s, n
        log(f"  {name}: {n} MoE layers on CPU -> {why}")
        if not why.startswith("did not fit"):
            return None, why
    return None, "did not fit even with most experts on CPU"


def run_split(name):
    gpus, extra = SPLITS[name]
    log(f"== {name} (GPUs {gpus}) ==")
    s, n = find_fit(name, gpus, extra)
    if not s:
        record(config=name, test="load", ok=False, reason=n)
        return None
    try:
        record(config=name, test="load", ok=True, n_cpu_moe=n, vram_mb=vram_used())
        record(config=name, test="gen", mtp=False, tps=gen_speed(8080))
        pp, pn = prefill_speed(8080)
        record(config=name, test="prefill", tps=pp, prompt_n=pn)
        if not QUICK or name in DEEP:
            dt, dn = gen_deep(8080)
            record(config=name, test="gen_deep", tps=dt, context_tokens=dn)
        for k in (1, 2, 3):
            record(config=name, test="team", mtp=False, **team([8080] * k))
        base_answers = sanity(8080)
        record(config=name, test="sanity", mtp=False, answers=base_answers)
    finally:
        s.stop()
    if QUICK and name not in DEEP:
        return n
    # MTP drafting variant: same placement if it fits, else a few more experts on CPU (the draft head needs VRAM)
    ok, why, nm = False, "", n
    for nm in [n] + [x for x in NCMOE_STEPS if x > n][:3]:
        s = Server(f"{name}_mtp{nm}", gpus, 8080, team_args(extra, nm, mtp=True))
        ok, why = s.start()
        if ok or not why.startswith("did not fit"):
            break
        log(f"  {name} MTP with {nm} MoE layers on CPU -> {why}")
    if ok:
        try:
            tps = gen_speed(8080)
            for k in (1, 3):
                record(config=name, test="team", mtp=True, **team([8080] * k))
            ans = sanity(8080)
            same = [a["answer"] == b["answer"] for a, b in zip(ans, base_answers)]
            record(config=name, test="sanity", mtp=True, answers=ans, identical_to_no_mtp=all(same))
        except Exception as e:          # a hung or broken MTP server is a result, not a crash
            log(f"  {name} MTP run failed: {e}")
            why, ok = f"MTP run failed: {str(e)[:150]}", False
        finally:
            s.stop()
    if ok:
        base_same = None
        if nm != n:   # fair comparison: speed without MTP at the same placement
            s = Server(f"{name}_nomtp{nm}", gpus, 8080, team_args(extra, nm))
            ok2, _ = s.start()
            if ok2:
                try:
                    base_same = gen_speed(8080)
                finally:
                    s.stop()
        record(config=name, test="gen", mtp=True, tps=tps, n_cpu_moe=nm, base_tps_same_placement=base_same)
    else:
        record(config=name, test="gen", mtp=True, error=why)
    # context ladder at the same placement, f16 and q8 KV cache
    for kv in ("f16", "q8_0"):
        best = None
        for ctx in LADDER:
            a = BASE + extra + ["-c", str(ctx), "--parallel", "1", "-ctk", kv, "-ctv", kv]
            if n:
                a += ["--n-cpu-moe", str(n)]
            s = Server(f"{name}_ctx{ctx}_{kv}", gpus, 8080, a)
            ok, why = s.start()
            try:
                if ok and chat(8080, "Say ok.", 4)["text"] is not None:
                    best = ctx
                    record(config=name, test="context", kv=kv, max_ctx=ctx, vram_mb=vram_used())
                    break
            except Exception as e:
                why = str(e)
            finally:
                s.stop()
            log(f"  {name} ctx {ctx} {kv}: {why}")
        if best is None:
            record(config=name, test="context", kv=kv, max_ctx=None)
    return n


def cpu_cores():
    """CPUs this container may use (cgroup quota first, then affinity)."""
    try:
        q, per = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if q != "max":
            return max(1, int(int(q) / int(per)))
    except Exception:
        pass
    return len(os.sched_getaffinity(0))


def run_two_engines(n_single):
    half = max(2, cpu_cores() // 2)
    log(f"== two engines, one per GPU ({half} CPU threads each) ==")
    a = BASE + ["-c", str(AGENT_CTX * 2), "--parallel", "2", "-t", str(half), "-tb", str(half)] + (["--n-cpu-moe", str(n_single)] if n_single else [])
    s0, s1 = Server("two_gpu0", "0", 8081, a), Server("two_gpu1", "1", 8082, a)
    ok0, w0 = s0.start(); ok1, w1 = s1.start()
    try:
        if not (ok0 and ok1):
            record(config="two_engines", test="load", ok=False, reason=w0 if not ok0 else w1)
            return
        record(config="two_engines", test="load", ok=True, n_cpu_moe=n_single, vram_mb=vram_used(), threads_each=half)
        record(config="two_engines", test="gen", mtp=False, tps=gen_speed(8081))
        for ports in ([8081], [8081, 8082], [8081, 8081, 8082], [8081, 8081, 8082, 8082]):
            record(config="two_engines", test="team", mtp=False, **team(ports))
        record(config="two_engines", test="sanity", mtp=False, answers=sanity(8081))
    finally:
        s0.stop(); s1.stop()


def run_hooks():
    """Optional other engines: engines/<name>.sh start|stop <gpus> <port>, serving an OpenAI-compatible API."""
    for hook in sorted((HERE / "engines").glob("*.sh")):
        name = hook.stem
        for gpus in ("0", "0,1"):
            tag = f"{name}_{'dual' if ',' in gpus else 'single'}"
            log(f"== hook {tag} ==")
            try:
                r = subprocess.run(["bash", str(hook), "start", gpus, "8090"], capture_output=True, text=True, timeout=TIMEOUT * 2)
            except subprocess.TimeoutExpired:
                record(config=tag, test="load", ok=False, reason="engine did not answer in time")
                subprocess.run(["bash", str(hook), "stop", gpus, "8090"], timeout=120)
                continue
            if r.returncode != 0:
                record(config=tag, test="load", ok=False, reason=(r.stdout + r.stderr).strip()[-200:])
                continue
            try:
                record(config=tag, test="load", ok=True, vram_mb=vram_used())
                record(config=tag, test="gen", mtp=False, tps=gen_speed(8090))
                for k in (1, 2, 3):
                    record(config=tag, test="team", mtp=False, **team([8090] * k))
                record(config=tag, test="sanity", mtp=False, answers=sanity(8090))
            except Exception as e:
                record(config=tag, test="error", reason=str(e)[:200])
            finally:
                subprocess.run(["bash", str(hook), "stop", gpus, "8090"], timeout=120)


def main():
    global HELP
    if not A.dry:
        HELP = subprocess.run([A.server, "--help"], capture_output=True, text=True).stdout
    gpus = gpu_info()
    mon = start_monitor()
    sysinfo = system_info()
    if not A.prefix:
        (RES / "hardware.json").write_text(json.dumps({"gpus": gpus, "ram_gb": ram_gb(), "model": MODEL, "system": sysinfo,
                                                    "settings": C}, indent=1))
    else:
        log(f"engine run: {A.prefix} ({A.server})")
    log(f"GPUs: {[(g['name'], g['vram_mb'], 'PCIe gen', g['pcie_gen'], 'x', g['pcie_width']) for g in gpus]}")
    only = set(A.only.split(",")) if A.only else None
    want = lambda k: only is None or k in only
    n_single = run_split("single") if want("single") else None
    if len(gpus) >= 2:
        for k in ("layer", "row", "tensor", "graph"):
            if want(k):
                run_split(k)
        if want("two_engines") and n_single is not None:
            run_two_engines(n_single)
    else:
        log("only one GPU found: dual-card tests skipped")
    if want("hooks"):
        try:
            run_hooks()
        except Exception as e:
            log(f"engine hooks stopped: {e}")
    if mon:
        mon.terminate()
    log("matrix finished")


if __name__ == "__main__":
    main()
