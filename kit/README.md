# Dual-GPU test kit (unattended)

**Question:** does a second GPU make local AI faster, and which way of using two cards wins:
for one agent, for an agent team, and for long context?

Model: Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF (Unsloth's starting quant for 24 GB). Engine: llama.cpp,
plus Basalt / Strata if you add their launch scripts in `engines/`.

## Machine to use
| What | Minimum | Why |
|---|---|---|
| GPUs | 2x RTX 3060 12GB in one machine | the test itself; card 1 alone gives the single-card baseline |
| PCIe | x8 or better per card (check the listing) | row/tensor split talks over PCIe; slow slots skew results |
| System RAM | 64 GB, 96 GB+ better | one card keeps MoE experts in RAM |
| Disk | 120 GB | model download is about 32 GB, plus llama.cpp build |
| Image | Ubuntu + CUDA 12 (a PyTorch/CUDA image is easiest) | builds llama.cpp with CUDA |

One machine covers everything.

## Run (unattended)
```
# copy this folder to the machine, then:
bash dry_run.sh                               # 2 min rehearsal, no GPU used
nohup bash run_all.sh > run.log 2>&1 &        # real run: setup + all tests + report
tail -f run.log                               # optional: watch progress
```
Expected time (quick profile): setup about 25 min (downloads run during the builds), tests about 60-75 min. Set PROFILE=full in config.env for every test on every setup (about 3x longer).
When `run.log` ends with `ALL DONE`, download `/workspace/dualgpu/results.tgz` and send it to me.
Re-run one setup only: `python3 runner.py --model "$(cat /workspace/dualgpu/model_path.txt)" --server /workspace/dualgpu/llama.cpp/build/bin/llama-server --only layer`

## What gets tested
| Setup | How |
|---|---|
| One card | GPU 0 only; experts that don't fit stay in RAM |
| Layer split | both cards, each holds half the layers |
| Row split | both cards work on every layer together |
| Tensor split | same idea, newer mode; recorded as unsupported if this build lacks it |
| Two engines | one server per card, agents spread across both |
| ik_llama.cpp | same GGUF file, full matrix including its own tensor-parallel "graph" split; better CPU offload for the one-card case |
| Avalon | same GGUF file, llama.cpp fork whose two-GPU pipeline is on by default with two NVIDIA cards (one card, layer, two engines) |
| Strata | same GGUF file, one card and both cards (`engines/strata.sh`) |
| Basalt | own NVFP4 build, one card and both cards in peer mode; RTX 50 series only, otherwise recorded as unsupported (`engines/basalt.sh`) |

For each setup:
1. **Fit:** the fewest MoE layers that must stay on CPU for a 3-agent team at the set context.
2. **One agent:** generation speed, prefill speed (8K-token prompt).
3. **Agent team:** 1, 2, 3 agents writing at once (4 for two engines). Each agent's speed and the total.
4. **MTP drafting on:** speed again, plus a check that answers are identical to MTP off.
5. **Longest context:** 192K, 128K, 64K, 32K, with F16 and Q8 KV cache.
6. **Answer check:** five fixed questions at temperature 0 (catches a broken setup, not a quality benchmark).
VRAM per card and PCIe link are recorded for every setup.

## Also recorded
- Link between cards: NVLink (none on the 3060), direct GPU-to-GPU support (P2P), measured copy speed GPU0 to GPU1 and CPU to each GPU (needs PyTorch), `nvidia-smi topo -m`.
- Power, temperature, clocks and live PCIe link every second for the whole run, to catch throttling.
- CPU model, driver and llama.cpp version.
- Generation speed with 24K tokens already in context, like a busy agent, not just an empty chat.

## Outputs
`results/summary.md` (tables + verdict), `results/chart_single.png`, `results/chart_team.png`,
`results/results.jsonl` (every number), `logs/` (every server log, for anything odd).

## Notes
- A setup that fails is a result ("did not fit", "unsupported"), never a stopped run.
- Flags this llama.cpp build doesn't know are skipped and logged.
- Numbers are from one host; PCIe and CPU differ between machines, so we report the host details.
