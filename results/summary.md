# Dual-GPU test results

**Hardware:** GPU0 NVIDIA GeForce RTX 3060 (12288 MB, PCIe gen 4 x16), GPU1 NVIDIA GeForce RTX 3060 (12288 MB, PCIe gen 4 x16), RAM 125.7 GB
**Model:** Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf  
**Link between cards:** no NVLink on this card. Direct GPU-to-GPU (P2P): False. GPU0 to GPU1 copy: 11.4 GB/s. CPU to each GPU: [26.1, 26.2] GB/s.  
**CPU:** 48 AMD EPYC 7352 24-Core Processor 1  **Driver:** 595.112.07  
**Agent context:** 32768 tokens each, 512 tokens generated per test

## Does it load, and where do the experts sit?

| Setup | Loads | MoE layers kept on CPU | VRAM used (MB) | Note |
|---|---|---|---|---|
| llama.cpp: one card | yes | 24 | [11747, 1] |  |
| llama.cpp: two cards, layer split | yes | 0 | [11213, 10647] |  |
| llama.cpp: two cards, row split | no | - | - | server exited |
| llama.cpp: two cards, tensor split | yes | 0 | [11569, 11569] |  |
| llama.cpp: two cards, graph (tensor-parallel) split | no | - | - | server exited |
| llama.cpp: two engines, one per card | yes | 24 | [10877, 10877] |  |
| ik_llama.cpp: one card | yes | 32 | [8613, 1] |  |
| ik_llama.cpp: two cards, layer split | yes | 0 | [11529, 11065] |  |
| ik_llama.cpp: two cards, row split | no | - | - | server exited |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | yes | 0 | [11529, 11065] |  |
| ik_llama.cpp: two engines, one per card | yes | 32 | [7715, 7715] |  |
| Avalon: one card | yes | 32 | [11699, 1] |  |
| Avalon: two cards, layer split | yes | 0 | [11765, 11207] |  |
| Strata: one card | yes | - | [11197, 1] |  |
| Strata: mtp_dual | yes | - | [11189, 11143] |  |
| Strata: mtp_single | yes | - | [11211, 1] |  |
| Strata: one card, own Compact build | yes | - | [10707, 1] |  |
| Strata: two cards | yes | - | [11179, 10951] |  |
| Basalt: one card | no | - | - | Basalt needs a Blackwell GPU (RTX 50 series); this card is not supported |
| Basalt: two cards | no | - | - | Basalt needs a Blackwell GPU (RTX 50 series); this card is not supported |

## Speed for one agent

| Setup | Generation tok/s | With MTP drafting | Generation with long context | Prefill tok/s |
|---|---|---|---|---|
| llama.cpp: one card | 51.3 | 70.7 (vs 45.9 without MTP, 32 expert layers on CPU) | 51.9 | 718.3 |
| llama.cpp: two cards, layer split | 75.1 | 110.0 | 68.2 | 2413.1 |
| llama.cpp: two cards, tensor split | 81.4 | - | - | 1705.6 |
| llama.cpp: two engines, one per card | 52.4 | - | - | - |
| ik_llama.cpp: one card | 51.8 | - | 37.8 | 519.6 |
| ik_llama.cpp: two cards, layer split | 77.2 | - | 47.7 | 1581.4 |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | 77.0 | - | - | 1570.7 |
| ik_llama.cpp: two engines, one per card | 52.2 | - | - | - |
| Avalon: one card | 60.6 | - | 56.4 | 1083.4 |
| Avalon: two cards, layer split | 64.5 | - | 59.1 | 2917.3 |
| Strata: one card | 82.2 | - | - | - |
| Strata: mtp_dual | 124.3 | - | 109.6 | 2610.0 |
| Strata: mtp_single | 124.2 | - | 101.8 | 2200.9 |
| Strata: one card, own Compact build | 74.7 | - | 64.2 | 1741.4 |
| Strata: two cards | 88.1 | - | - | - |

## Agent team (all agents writing at the same time)

| Setup | Agents | Each agent tok/s | Total tok/s | MTP |
|---|---|---|---|---|
| llama.cpp: one card | 1 | 53.4 | 48.8 | off |
| llama.cpp: one card | 2 | 43.8 | 82.7 | off |
| llama.cpp: one card | 3 | 32.9 | 93.3 | off |
| llama.cpp: one card | 1 | 71.9 | 65.8 | on |
| llama.cpp: one card | 3 | 35.2 | 98.1 | on |
| llama.cpp: two cards, layer split | 1 | 74.6 | 67.6 | off |
| llama.cpp: two cards, layer split | 2 | 63.4 | 121.5 | off |
| llama.cpp: two cards, layer split | 3 | 50.3 | 143.6 | off |
| llama.cpp: two cards, layer split | 1 | 113.1 | 107.6 | on |
| llama.cpp: two cards, layer split | 3 | 76.4 | 207.7 | on |
| llama.cpp: two cards, tensor split | 1 | 83.7 | 76.5 | off |
| llama.cpp: two cards, tensor split | 2 | 68.5 | 128.8 | off |
| llama.cpp: two cards, tensor split | 3 | 57.7 | 161.3 | off |
| llama.cpp: two engines, one per card | 1 | 52.0 | 49.3 | off |
| llama.cpp: two engines, one per card | 2 | 48.0 | 86.8 | off |
| llama.cpp: two engines, one per card | 3 | 38.6 | 96.9 | off |
| llama.cpp: two engines, one per card | 4 | 32.7 | 122.5 | off |
| ik_llama.cpp: one card | 1 | 38.2 | 37.1 | off |
| ik_llama.cpp: one card | 2 | 33.8 | 60.5 | off |
| ik_llama.cpp: one card | 3 | 26.6 | 74.8 | off |
| ik_llama.cpp: two cards, layer split | 1 | 47.9 | 46.6 | off |
| ik_llama.cpp: two cards, layer split | 2 | 43.4 | 76.7 | off |
| ik_llama.cpp: two cards, layer split | 3 | 32.5 | 91.5 | off |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | 1 | 63.8 | 61.6 | off |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | 2 | 43.4 | 81.7 | off |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | 3 | 32.6 | 91.6 | off |
| ik_llama.cpp: two engines, one per card | 1 | 52.2 | 49.6 | off |
| ik_llama.cpp: two engines, one per card | 2 | 50.2 | 94.7 | off |
| ik_llama.cpp: two engines, one per card | 3 | 36.9 | 87.2 | off |
| ik_llama.cpp: two engines, one per card | 4 | 30.6 | 114.6 | off |
| Avalon: one card | 1 | 60.5 | 54.7 | off |
| Avalon: one card | 2 | 50.7 | 96.8 | off |
| Avalon: one card | 3 | 43.0 | 120.4 | off |
| Avalon: one card | 1 | 95.5 | 91.1 | on |
| Avalon: one card | 3 | error | Remote end closed connection without response | on |
| Avalon: two cards, layer split | 1 | 64.5 | 58.2 | off |
| Avalon: two cards, layer split | 2 | 54.8 | 106.1 | off |
| Avalon: two cards, layer split | 3 | 47.3 | 134.1 | off |
| Strata: one card | 1 | 81.6 | 81.2 | off |
| Strata: one card | 2 | 64.0 | 126.9 | off |
| Strata: one card | 3 | 54.6 | 160.0 | off |
| Strata: mtp_dual | 1 | 121.5 | 115.6 | off |
| Strata: mtp_dual | 2 | 66.1 | 130.5 | off |
| Strata: mtp_dual | 3 | 60.3 | 179.0 | off |
| Strata: mtp_single | 1 | 110.5 | 105.6 | off |
| Strata: mtp_single | 2 | 64.3 | 127.1 | off |
| Strata: mtp_single | 3 | 57.4 | 170.2 | off |
| Strata: one card, own Compact build | 1 | 79.2 | 77.3 | off |
| Strata: one card, own Compact build | 2 | 43.9 | 86.7 | off |
| Strata: one card, own Compact build | 3 | 36.7 | 108.6 | off |
| Strata: two cards | 1 | 87.7 | 87.3 | off |
| Strata: two cards | 2 | 68.7 | 135.6 | off |
| Strata: two cards | 3 | 58.7 | 171.0 | off |

## Longest context that loads (one agent, same expert placement)

| Setup | F16 KV cache | Q8 KV cache |
|---|---|---|
| llama.cpp: one card | 98304 | 98304 |
| llama.cpp: two cards, layer split | 98304 | 196608 |
| ik_llama.cpp: one card | 196608 | 196608 |
| ik_llama.cpp: two cards, layer split | 98304 | 196608 |
| Avalon: two cards, layer split | 98304 | 196608 |

## Answer check (same questions, temperature 0)

| Setup | Passed | MTP answers identical |
|---|---|---|
| llama.cpp: one card | 5/5 | True |
| llama.cpp: two cards, layer split | 4/5 | True |
| llama.cpp: two cards, tensor split | 5/5 | - |
| llama.cpp: two engines, one per card | 5/5 | - |
| ik_llama.cpp: one card | 5/5 | - |
| ik_llama.cpp: two cards, layer split | 5/5 | - |
| ik_llama.cpp: two cards, graph (tensor-parallel) split | 5/5 | - |
| ik_llama.cpp: two engines, one per card | 5/5 | - |
| Avalon: one card | 5/5 | - |
| Avalon: two cards, layer split | 4/5 | - |
| Strata: one card | 5/5 | - |
| Strata: mtp_dual | 4/5 | - |
| Strata: mtp_single | 5/5 | - |
| Strata: one card, own Compact build | 5/5 | - |
| Strata: two cards | 5/5 | - |

## Power and heat while testing

| Setup | Avg power, all GPUs (W) | Max temp (C) | Lowest SM clock seen (MHz) |
|---|---|---|---|
| Strata: one card | 163 | 47 | 210 |
| Strata: mtp_dual | 111 | 48 | 210 |
| Strata: mtp_single | 77 | 46 | 210 |
| Strata: one card, own Compact build | 85 | 48 | 210 |
| Strata: two cards | 197 | 52 | 210 |
| Basalt: one card | 76 | 42 | 210 |
| Basalt: two cards | 76 | 42 | 210 |

## Verdict

- **Fastest single agent:** Strata: mtp_dual, 124.3 tok/s
- **Best agent team (3+ agents):** llama.cpp: two cards, layer split, 3 agents, 207.7 tok/s total
- **Longest context:** llama.cpp: two cards, layer split, 196608 tokens with q8_0 KV cache
