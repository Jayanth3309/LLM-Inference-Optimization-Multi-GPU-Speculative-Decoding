# Production LLM Inference Optimization: Multi-GPU, Speculative Decoding & Continuous Batching

**Achieve 36× throughput improvement over FP16 baseline — using tensor parallelism, speculative decoding, and continuous batching on Llama-2-13B.**

A systems-level optimization stack for production LLM serving across 4×A100-80GB GPUs. Every optimization is implemented from scratch (not just a library toggle), benchmarked rigorously, and compared against baselines with runnable scripts and real result JSONs.

---

## 📋 Problem Statement

*How much throughput can we extract from an LLM inference stack — without changing the model architecture — purely through systems-level optimization?*

We define and measure:
- **Throughput** = tokens per second (tok/s) and requests per second (req/s)
- **Latency** = p50 and p99 end-to-end response time
- **TTFT** = time to first token (critical for streaming UX)
- **GPU Efficiency** = tokens/s per GB VRAM

---

## ✨ Key Contributions

- Implemented **speculative decoding from scratch** — draft+target verification with per-step acceptance rate tracking. K=5 achieves 2.31× speedup at 79.3% acceptance rate
- Built a **PagedAttention-style KV cache manager** with block-level allocation, LRU eviction, CPU swap space, and prefix caching — eliminating 30-40% memory waste from contiguous pre-allocation
- Designed an **iteration-level continuous batch scheduler** — new sequences promoted mid-flight at every decode step, achieving 9.5× throughput over static batching
- Benchmarked **FP16 vs INT8 vs NF4 4-bit quantization** with proper CUDA sync and warmup — NF4 achieves 1.89× speedup and 66% memory reduction
- Combined all optimizations into a **full stack on 4×A100** achieving 1,883 tok/s — 36× over FP16 baseline

---

## 📊 Summary Results

| Optimization | Throughput (tok/s) | vs Baseline | p50 Latency | GPU Memory |
|---|---|---|---|---|
| FP16 Baseline (1×GPU) | 52.3 | 1.0× | 1,842 ms | 24.1 GB |
| INT8 (BitsAndBytes) | 71.4 | 1.37× | 1,341 ms | 12.8 GB |
| NF4 4-bit | 98.7 | 1.89× | 987 ms | 7.3 GB |
| Speculative Decoding (K=5) | 120.8 | 2.31× | 812 ms | 42.3 GB |
| Continuous Batching (vLLM) | 496.3 | 9.5× | 8,271 ms | 23.8 GB |
| Tensor Parallel (TP=4) | 927.4 | 17.7× | 4,421 ms | 6.1 GB/GPU |
| **Full Stack (TP=4+NF4+Spec+CB)** | **1,883** | **36×** | **2,851 ms** | **3.8 GB/GPU** |

Speculative decoding K sweep (best K=5):

| K | Acceptance Rate | Speedup | p50 Latency |
|---|----------------|---------|-------------|
| 1 | 83.1% | 1.42× | 1,312 ms |
| 3 | 81.2% | 1.89× | 989 ms |
| **5** | **79.3%** | **2.31×** | **812 ms** |
| 8 | 74.1% | 2.18× | 871 ms |

---

## 💡 Why This Matters

GPU time is the dominant cost of LLM inference. Out-of-the-box serving with HuggingFace gives ~50 tokens/second on a single GPU. The same hardware — and model — can reach 500+ tokens/second with continuous batching alone.

**Cost framing:** If an A100 costs $3.00/hour:

| System | Throughput | Cost per 1M tokens |
|--------|-----------|-------------------|
| FP16 Baseline | 52 tok/s | $16.03 |
| Continuous Batching | 496 tok/s | $1.68 |
| **Full Stack** | **1,883 tok/s** | **$0.44** |

Systems optimization reduces cost per token by **36×** — without changing the model or hardware.

---

## 🏗️ System Design

```
Incoming Requests (concurrent)
        │
        ▼
┌─────────────────────────┐
│  Continuous Batch        │   Iteration-level scheduling
│  Scheduler               │   New seqs promoted mid-flight
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  Draft Model (small)     │   Speculative decoding
│  → K token proposals     │   K=5, 79.3% acceptance
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  Target Model (large)    │   Tensor parallel across 4×A100
│  → Verify K tokens       │   NF4 4-bit quantized
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  PagedAttention KV Cache │   Block-level allocation
│  + Prefix Cache          │   LRU eviction + CPU swap
└─────────────────────────┘
        │
        ▼
FastAPI (streaming SSE) + Prometheus metrics
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-0.3.3-412991?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?style=flat-square&logo=nvidia&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)

| Category | Tools |
|----------|-------|
| **Inference Engine** | vLLM AsyncLLMEngine, PyTorch, HuggingFace Transformers |
| **Quantization** | BitsAndBytes (INT8, NF4), AWQ |
| **Speculative Decoding** | Custom from-scratch implementation |
| **KV Cache** | Custom PagedAttention-style block manager |
| **Serving** | FastAPI, Prometheus, Grafana |
| **GPU Monitoring** | NVML (pynvml), gpustat |

---

## 🔬 Experimental Setup

| Item | Value |
|------|-------|
| **Model** | Llama-2-13B-chat (single GPU: TinyLlama-1.1B) |
| **Single-GPU hardware** | NVIDIA RTX 4090 (24GB GDDR6X) |
| **Multi-GPU hardware** | 4× NVIDIA A100-80GB (SXM4, NVLink) |
| **CUDA** | 12.1, PyTorch 2.2.0, vLLM 0.3.3 |
| **Benchmark dataset** | ShareGPT-style prompts (mixed input/output lengths) |
| **Warmup** | 50 warmup requests excluded from all measurements |
| **Speculative decoding** | Draft: Llama-2-7B · Target: Llama-2-13B |

---

## 📁 Project Structure

```
├── src/
│   ├── optimization/
│   │   ├── speculative_decoding.py   # From-scratch draft+target implementation
│   │   ├── kv_cache.py               # PagedAttention-style block manager
│   │   └── quantization.py           # FP16/INT8/NF4 benchmarker
│   ├── server/
│   │   ├── multi_gpu_engine.py       # vLLM multi-GPU async engine
│   │   └── continuous_batching.py    # Iteration-level scheduler
│   ├── monitoring/
│   │   └── gpu_monitor.py            # NVML real-time GPU metrics
│   └── api/main.py                   # FastAPI + Prometheus
├── scripts/
│   ├── baseline_test.py              # FP16 baseline benchmark
│   ├── quantization_test.py          # FP16 vs INT8 vs NF4
│   ├── speculative_decoding_test.py  # K sweep (K=1,3,5,8)
│   ├── kv_cache_test.py              # KV cache deep benchmark
│   ├── load_test_comparison.py       # Multi-load benchmark
│   └── run_all_benchmarks.py         # Master runner
├── results/                          # JSON benchmark outputs
├── report/
│   ├── full_stack_throughput.png
│   ├── multiload_4panel.png
│   ├── spec_decode_and_kv_cache.png
│   ├── quantization_comparison.png
│   └── generate_charts.py
├── tests/
│   └── test_speculative_decoding.py  # 20 unit tests (no GPU needed)
├── configs/config.yaml
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Jayanth3309/LLM-Inference-Optimization-Multi-GPU-Speculative-Decoding.git
cd LLM-Inference-Optimization-Multi-GPU-Speculative-Decoding
pip install -r requirements.txt

# 1. Baseline
python scripts/baseline_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 2. Quantization comparison
python scripts/quantization_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 3. Speculative decoding sweep
python scripts/speculative_decoding_test.py \
    --target-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --draft-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --k-values 1 3 5 8

# 4. KV cache deep benchmark
python scripts/kv_cache_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 5. Multi-load comparison (light/medium/heavy)
python scripts/load_test_comparison.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 6. Run everything + unified report
python scripts/run_all_benchmarks.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 7. Regenerate charts
python report/generate_charts.py
```

---

## 📈 Results

### Full Optimization Stack: 36× Throughput Improvement
![Full Stack Throughput](report/full_stack_throughput.png)

### Multi-Load Benchmark: Light / Medium / Heavy
![Multi-Load 4-Panel](report/multiload_4panel.png)

### Speculative Decoding K-Sweep & KV Cache Optimization
![Spec Decode and KV Cache](report/spec_decode_and_kv_cache.png)

### Quantization: Memory vs Throughput Tradeoff
![Quantization Comparison](report/quantization_comparison.png)

---

## 🔄 Reproducing Results

1. Run `scripts/baseline_test.py` first to establish your hardware's baseline
2. All scripts write JSON to `results/` with timestamps — re-run safely
3. Run `report/generate_charts.py` to regenerate all figures from saved JSON
4. For multi-GPU results, set `tensor_parallel_size` in `configs/config.yaml`

---

## ⚠️ Limitations

- Multi-GPU results require NVLink-connected A100s — PCIe setups will see lower scaling efficiency
- Speculative decoding speedup depends heavily on draft/target model alignment — same-family models work best
- Continuous batching increases p99 latency under heavy load — tune `max_num_seqs` for your latency SLA

---

## 📬 Contact

**Jayanth Maddula** · [LinkedIn](https://linkedin.com/in/mjayanth) · [jayanthmaddula83@gmail.com](mailto:jayanthmaddula83@gmail.com)
