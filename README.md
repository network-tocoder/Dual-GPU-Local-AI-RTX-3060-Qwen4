# Is a Second RTX 3060 Worth It for Local AI? (4 Engines Tested)

![GPUs](https://img.shields.io/badge/GPUs-2x%20RTX%203060%2012GB-76b900)
![Model](https://img.shields.io/badge/Model-Qwen4%2035B--A3B-1f6feb)
![Engines](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20ik__llama.cpp%20%7C%20Avalon%20%7C%20Strata-orange)
![Cloud API](https://img.shields.io/badge/Cloud%20API-%240-brightgreen)

📺 **Video:** [Watch on YouTube](https://www.youtube.com/watch?v=pwIgNh7-p78)

[![Watch the video](https://img.youtube.com/vi/pwIgNh7-p78/maxresdefault.jpg)](https://www.youtube.com/watch?v=pwIgNh7-p78)

Test kit, commands and full results from the NetworkCoder video on running **Qwen4 35B-A3B** on one and two **RTX 3060 12GB** cards.

Model: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ4_XS` (~32 GB, two files).
Engines: llama.cpp, ik_llama.cpp, Avalon, Strata. (Basalt needs an RTX 50 series card.)

## Results at a glance

**One agent, tokens per second (writing)**

| Setup | 1 card | 2 cards |
|---|---|---|
| llama.cpp | 51.3 | 75.1 (layer split) |
| llama.cpp + MTP | 70.7 | **110.0** |
| llama.cpp tensor split | - | 81.4 |
| llama.cpp row split | - | did not run ("does not support split buffers") |
| ik_llama.cpp | 51.8 (drops to 37.8 after a long prompt) | 77.2 layer · 77.0 graph |
| Avalon | 60.6 (MTP 95.5, one agent only) | 64.5 |
| Strata (MTP off) | 82.2 | 88.1 |
| **Strata + MTP** | **124.2** | 124.3 |

**Three agents at once, total tokens per second**

| Setup | Total |
|---|---|
| llama.cpp, 2 cards, layer split + MTP | **207.7** (~76 each) |
| Strata, 2 cards / 1 card (MTP on) | ~179 / ~170 (requests take turns) |
| llama.cpp, 2 cards, tensor split | 161.3 |
| llama.cpp, 2 cards, layer split | 143.6 |
| llama.cpp, 1 card + MTP / 1 card | 98.1 / 93.3 |
| Two engines, one per card (threads split) | 4 agents: 122.5 |

**Other results**
- Prompt reading: one card 718 tok/s · two cards layer split 2,413 · tensor 1,706 · Avalon two cards 2,917.
- Longest context: one card 96K · two cards 192K with 8-bit KV cache (`-ctk q8_0 -ctv q8_0`) · ik_llama.cpp 192K on one card.
- Link: no NVLink on the 3060, no direct GPU-to-GPU copy. GPU0 to GPU1 11.4 GB/s, CPU to each GPU 26 GB/s.
- System RAM used: two cards ~9 GB (~18 GB with some experts on CPU) · Strata ~38 GB. Plan 32 GB for two cards, 64 GB for one card or Strata.
- Max GPU temperature: 65 °C.

Full tables: [`results/summary.md`](results/summary.md) · every number: [`results/results.jsonl`](results/results.jsonl) · table: [`results/results_table.csv`](results/results_table.csv).
Numbers come from one machine (2x RTX 3060 12GB, PCIe 4.0 x16 each). Your CPU, RAM and slots will shift them.

## Which setup should you use?

1. **You have one 3060 today:** try Strata with MTP before buying anything (51 to 124 tok/s here).
2. **One fast agent:** Strata + MTP, or llama.cpp on two cards with layer split + MTP (110).
3. **A team of agents:** two cards, llama.cpp, layer split + MTP (~208 total for three agents).
4. **Long context:** two cards with the 8-bit KV cache (192K).
5. **Two different cards** (not tested here): give the faster card the bigger share with `-ts`, make it the main GPU with `-mg`, start with layer split.

## Commands

One card, llama.cpp (keep 24 layers of experts on the CPU):
```
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on \
  -ot per_layer_token_embd=CPU -c 98304 --parallel 3 --n-cpu-moe 24
```
One card + MTP (needs a little more room, so 32 layers on the CPU):
```
llama-server ... --n-cpu-moe 32 --spec-type draft-mtp --spec-draft-n-max 2
```
Two cards, layer split + MTP (the setup to try first):
```
CUDA_VISIBLE_DEVICES=0,1 llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on \
  -ot per_layer_token_embd=CPU -sm layer -ts 1,1 -c 98304 --parallel 3 \
  --spec-type draft-mtp --spec-draft-n-max 2
```
Two cards, 192K context: add `-ctk q8_0 -ctv q8_0` and `-c 196608`.

Two cards, tensor split: `-sm tensor -ts 1,1` (row split `-sm row` does not load this model).

Two engines, one per card (split the CPU threads, or they fight over the cores):
```
CUDA_VISIBLE_DEVICES=0 llama-server ... --port 8081 -t 11 -tb 11 --n-cpu-moe 24
CUDA_VISIBLE_DEVICES=1 llama-server ... --port 8082 -t 11 -tb 11 --n-cpu-moe 24
```
ik_llama.cpp graph mode: `-sm graph -ts 1,1`

Strata (its own `--gpu` flag picks the cards):
```
strata launch --family qwen4-35b-a3b --model UD-IQ4_XS --model-path <folder> \
  --context 96k --mtp on --gpu 0      # use --gpu 0,1 for two cards
```
Check how your cards are connected: `nvidia-smi topo -m`

## Run the whole test yourself

The [`kit/`](kit) folder runs every setup unattended and writes the report:
```
cd kit
bash dry_run.sh                         # 2 min rehearsal, no GPU used
nohup bash run_all.sh > run.log 2>&1 &  # setup + all tests + report
```
Details, settings and what each test measures: [`kit/README.md`](kit/README.md).
Needs Linux, CUDA 12, two NVIDIA cards, ~120 GB disk, 64 GB+ RAM.

## Links
- llama.cpp multi-GPU guide: https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp
- Unsloth MTP guide: https://unsloth.ai/docs/models/mtp
- NVIDIA NVLink: https://www.nvidia.com/en-in/design-visualization/nvlink-bridges/
