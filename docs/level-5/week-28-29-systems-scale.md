## Week 28–29: Systems & Scale

### Lesson 68: Distributed Training & Parallelism

Training GPT-3 on a single GPU would take over 300 years. Training it on 1024 GPUs took about 2 weeks. Understanding distributed training is essential for anyone working on modern AI systems — even if you're fine-tuning rather than pretraining, the techniques matter at scale.

**Data Parallelism**

The simplest approach: replicate the model on N GPUs, split each batch into N mini-batches, and run one mini-batch on each GPU. After the forward and backward pass, **all-reduce** averages the gradients across all GPUs, and each GPU updates its copy of the weights identically.

Effective batch size = per-GPU batch size × N GPUs. With 8 GPUs and batch size 32 per GPU, the effective batch size is 256. Larger batches converge differently — you typically need to scale the learning rate proportionally (linear scaling rule).

**Model Parallelism**

When a model is too large to fit on a single GPU, split it across GPUs:

- **Tensor parallelism**: split individual layers across GPUs. A matrix multiplication (4096 × 4096) can be split so each GPU handles (4096 × 2048), then results are combined.
- **Pipeline parallelism**: assign different layers to different GPUs. GPU 1 runs layers 1-24, GPU 2 runs layers 25-48, etc. Micro-batching keeps all GPUs busy.

**Fully Sharded Data Parallelism (FSDP) / DeepSpeed ZeRO**

The best of both worlds: shard model parameters, gradients, and optimizer states across GPUs. Each GPU only stores a fraction of the model. Before a layer's forward pass, **all-gather** collects the full parameters from all GPUs; after the backward pass, **reduce-scatter** distributes the gradient shards. This reduces per-GPU memory from O(model) to O(model/N).

**Gradient Accumulation**: When you can't fit a large batch in GPU memory, compute gradients on small batches and accumulate them before updating weights. Accumulating gradients over 4 steps with batch size 8 = effective batch size 32.

**Mixed Precision Training**: Use FP16 for forward/backward pass (faster, less memory) but keep a master copy of weights in FP32 for the update step (numerical stability). This nearly halves memory usage and doubles throughput on modern GPUs.

python

```python
import torch
import torch.nn as nn

# Gradient accumulation example
model = nn.Linear(100, 10)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
accumulation_steps = 4

for step in range(20):
    x = torch.randn(8, 100)   # small batch that fits in memory
    y = torch.randint(0, 10, (8,))

    loss = nn.functional.cross_entropy(model(x), y)
    loss = loss / accumulation_steps  # normalize by accumulation steps
    loss.backward()                    # accumulate gradients

    if (step + 1) % accumulation_steps == 0:
        optimizer.step()               # update only every N steps
        optimizer.zero_grad()
        print(f"Update at step {step+1}, effective batch = {8 * accumulation_steps}")

# Memory estimation for different parallelism strategies
def estimate_gpu_memory(params_billions, strategy="none", n_gpus=1):
    """Estimate per-GPU memory in GB."""
    params = params_billions * 1e9

    if strategy == "none":
        # Full model: weights(FP16) + gradients(FP16) + optimizer(FP32 master + momentum + variance)
        mem = params * (2 + 2 + 12)  # 16 bytes per param
    elif strategy == "data_parallel":
        # Same as none — full model on each GPU
        mem = params * 16
    elif strategy == "zero_stage1":
        # Shard optimizer states
        mem = params * (2 + 2 + 12 / n_gpus)
    elif strategy == "zero_stage2":
        # Shard optimizer + gradients
        mem = params * (2 + 2/n_gpus + 12/n_gpus)
    elif strategy == "zero_stage3":
        # Shard everything
        mem = params * (2 + 2 + 12) / n_gpus

    return mem / 1e9  # convert to GB

print("\n=== Memory per GPU (in GB) ===")
for model_size in [7, 13, 70]:
    print(f"\n{model_size}B parameter model:")
    for strategy in ["none", "data_parallel", "zero_stage1", "zero_stage2", "zero_stage3"]:
        mem = estimate_gpu_memory(model_size, strategy, n_gpus=8)
        print(f"  {strategy:20s}: {mem:8.1f} GB")
```

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Distributed Training — Hugging Face | Guide | <https://huggingface.co/docs/transformers/parallelism> |
| DeepSpeed — Microsoft | Documentation | <https://www.deepspeed.ai> |
| PyTorch FSDP Tutorial | Tutorial | <https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html> |
| Efficient Training — Hugging Face | Guide | <https://huggingface.co/docs/transformers/perf_train_gpu_one> |
| All-Reduce Explained | Blog | <https://tech.preferred.jp/en/blog/technologies-behind-distributed-deep-learning-allreduce/> |

---

### Lesson 69: GPU Programming & Model Optimization

Understanding what happens at the hardware level explains *why* certain architectures are fast and others are slow, why batch size matters, and why techniques like quantization and Flash Attention exist. You don't need to write CUDA kernels, but understanding the concepts makes you a better ML engineer.

**The GPU Memory Hierarchy**

A GPU has thousands of small cores but limited memory bandwidth. The performance bottleneck is usually **memory**, not compute:

- **HBM (High Bandwidth Memory)**: 40-80 GB, ~2 TB/s bandwidth. This is where tensors live.
- **SRAM (on-chip)**: ~20 MB per streaming multiprocessor, ~19 TB/s. Tiny but incredibly fast.
- **Registers**: per-thread, fastest possible.

Most operations are **memory-bound** — they spend more time moving data than computing. Matrix multiplication is one of the few **compute-bound** operations, which is why transformers (built on matrix multiplication) are well-suited for GPUs.

**Quantization — Shrinking Models**

Reducing the precision of weights from FP32 to smaller formats:

| Precision | Bits | Memory | Quality Impact |
| --- | --- | --- | --- |
| FP32 | 32 | Baseline | Perfect |
| FP16/BF16 | 16 | 2× smaller | Minimal |
| INT8 | 8 | 4× smaller | Small quality loss |
| INT4 | 4 | 8× smaller | Noticeable but usable |

A 70B parameter model in FP16 requires 140 GB. In INT4, it fits in ~35 GB — runnable on a single high-end GPU. Techniques like GPTQ, AWQ, and GGUF make this possible with minimal quality degradation.

**Flash Attention — Making Attention Fast**

Standard attention computes the full N×N attention matrix and stores it in HBM. Flash Attention never materializes this matrix — it computes attention in blocks, keeping intermediate results in fast SRAM. This reduces memory from O(N²) to O(N) and improves speed by 2-4×.

**KV Cache — Speeding Up Generation**

During autoregressive generation, each new token attends to all previous tokens. Without caching, generating token 100 recomputes attention for tokens 1-99. The **KV cache** stores the Key and Value tensors for all previous tokens, so each new token only computes its own Q and attends to the cached K/V. This turns generation from O(N²) to O(N) per token, but the cache grows with sequence length — for a 7B model with 32K context, the KV cache alone can be 8+ GB.

python

```python
import numpy as np

# Quantization simulation
def quantize(weights, bits):
    """Simulate quantization to n bits."""
    n_levels = 2 ** bits
    w_min, w_max = weights.min(), weights.max()
    scale = (w_max - w_min) / (n_levels - 1)

    # Quantize: map to integer levels
    quantized = np.round((weights - w_min) / scale).astype(int)
    # Dequantize: map back to float
    dequantized = quantized * scale + w_min

    error = np.sqrt(np.mean((weights - dequantized) ** 2))
    return dequantized, error

# Simulate quantizing a weight matrix
np.random.seed(42)
weights = np.random.randn(1000, 1000).astype(np.float32)

print("=== Quantization Quality ===")
for bits in [32, 16, 8, 4, 2]:
    _, rmse = quantize(weights, bits)
    memory_mb = weights.size * bits / 8 / 1e6
    print(f"  {bits:2d}-bit: RMSE = {rmse:.6f}, memory = {memory_mb:.1f} MB")

# KV Cache size estimation
def kv_cache_size_gb(n_layers, d_model, n_heads, seq_len, batch_size=1, dtype_bytes=2):
    """Estimate KV cache size in GB."""
    # K and V for each layer, each head
    cache_size = 2 * n_layers * seq_len * d_model * batch_size * dtype_bytes
    return cache_size / 1e9

print("\n=== KV Cache Sizes ===")
configs = [
    ("Llama-7B",   32, 4096, 32),
    ("Llama-13B",  40, 5120, 40),
    ("Llama-70B",  80, 8192, 64),
    ("GPT-4 est.", 120, 12288, 96),
]
for name, layers, d_model, heads in configs:
    for seq_len in [2048, 8192, 32768]:
        size = kv_cache_size_gb(layers, d_model, heads, seq_len)
        print(f"  {name:12s} @ {seq_len:>5d} tokens: {size:.1f} GB")

# Flash Attention memory comparison
print("\n=== Flash Attention Memory Savings ===")
for seq_len in [512, 2048, 8192, 32768]:
    standard_mem = seq_len ** 2 * 2 / 1e9   # N² attention matrix in FP16
    flash_mem = seq_len * 256 * 2 / 1e9      # O(N) with block size 256
    print(f"  seq_len={seq_len:>5d}: standard={standard_mem:.3f}GB, "
          f"flash={flash_mem:.6f}GB, savings={standard_mem/flash_mem:.0f}x")
```

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Flash Attention — Paper | Paper | <https://arxiv.org/abs/2205.02658> |
| GPU Programming — CUDA | Tutorial | <https://docs.nvidia.com/cuda/cuda-c-programming-guide/> |
| Quantization — Hugging Face | Guide | <https://huggingface.co/docs/transformers/quantization> |
| Making Deep Learning Go Brrrr | Blog | <https://horace.io/brrr_intro.html> |
| LLM Inference Optimization | Blog | <https://lilianweng.github.io/posts/2023-01-10-inference-optimization/> |

---

