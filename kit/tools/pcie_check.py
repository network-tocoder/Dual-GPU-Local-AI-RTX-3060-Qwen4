"""Measures how fast data moves: CPU->each GPU, and GPU0->GPU1 (direct peer-to-peer or through the CPU).
Needs PyTorch with CUDA. Prints one JSON line."""
import json, time
try:
    import torch
except ImportError:
    print(json.dumps({"skipped": "torch not installed"})); raise SystemExit
def sync_all():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
def gbps(fn, nbytes, reps=10):
    fn(); sync_all(); t = time.time()
    for _ in range(reps): fn()
    sync_all(); return round(nbytes * reps / (time.time() - t) / 1e9, 1)
n = torch.cuda.device_count(); size = 512 * 1024 * 1024
out = {"gpus": n, "host_to_gpu_GBps": []}
host = torch.empty(size, dtype=torch.uint8).pin_memory()
for i in range(n):
    with torch.cuda.device(i):
        d = torch.empty(size, dtype=torch.uint8, device=f"cuda:{i}")
        out["host_to_gpu_GBps"].append(gbps(lambda: d.copy_(host, non_blocking=True), size))
if n >= 2:
    out["p2p_possible"] = torch.cuda.can_device_access_peer(0, 1)
    a = torch.empty(size, dtype=torch.uint8, device="cuda:0"); b = torch.empty(size, dtype=torch.uint8, device="cuda:1")
    out["gpu0_to_gpu1_GBps"] = gbps(lambda: b.copy_(a, non_blocking=True), size)
print(json.dumps(out))
