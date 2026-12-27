"""Pretend llama-server for the dry run. Loads or 'runs out of memory' by a simple rule,
answers /health and /v1/chat/completions with llama.cpp-style timings. Fast: no GPU, no model."""
import json, os, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

a = sys.argv[1:]
def opt(*names, default=None):
    for n in names:
        if n in a:
            return a[a.index(n) + 1]
    return default
port = int(opt("--port")); ctx = int(opt("-c", default="4096")); par = int(opt("--parallel", default="1"))
ncmoe = int(opt("--n-cpu-moe", default="0")); sm = opt("-sm", default="none"); kv = opt("-ctk", default="f16")
gpus = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
print(f"mock llama-server ctx={ctx} parallel={par} ncmoe={ncmoe} sm={sm} gpus={gpus}", flush=True)
if sm == "tensor":
    print("error: invalid argument: -sm tensor", flush=True); sys.exit(1)
weights = max(17000 - ncmoe * 420, 4000)
kv_mb = ctx * (0.05 if kv == "f16" else 0.027)
per_gpu = (weights + kv_mb) / gpus + 600
time.sleep(1)
if per_gpu > 11800:
    print(f"ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory ({per_gpu:.0f} MB)", flush=True)
    sys.exit(1)
base = (62 if gpus == 2 and ncmoe == 0 else 40 - ncmoe * 0.6) * (1.25 if "--spec-type" in a else 1)
busy = [0]; lock = threading.Lock()

class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = b["messages"][0]["content"]
        with lock: busy[0] += 1; k = busy[0]
        n = b.get("max_tokens", 16); tps = base / (1 + 0.35 * (k - 1)); pn = len(q) // 4
        time.sleep(n / tps / 40 + 0.05)
        with lock: busy[0] -= 1
        ans = {"17": "391", "sorted": "[3, 2, 1]", "keyword": "def", "Japan": "Tokyo", "Reverse": "tnega"}
        txt = next((v for k2, v in ans.items() if k2 in q), "ok")
        out = {"choices": [{"message": {"content": txt}}], "usage": {"completion_tokens": n},
               "timings": {"predicted_n": n, "predicted_per_second": round(tps, 2),
                           "prompt_n": pn, "prompt_per_second": round(1800 / gpus ** 0.1, 1)}}
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
