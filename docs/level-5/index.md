# Level 5: Practitioner (Weeks 25–30)

*"I want to work on a core AI team."*

**Prerequisites:** Level 4 completed. Strong grasp of linear algebra, calculus, and probability. Comfortable implementing models in PyTorch.

**By the end of this level, you will:**

- Understand probability theory deeply enough to derive ML algorithms from first principles
- Implement and train generative models (VAEs, GANs, diffusion)
- Understand distributed training and GPU optimization
- Reproduce results from a research paper
- Be prepared for core AI engineering and research roles

---

## Level 5: Practitioner — Summary

**What you've learned:**

- Probability theory from first principles: MLE, MAP, Bayesian inference, conjugate priors
- Three major generative model architectures: VAEs (latent space + reparameterization trick), GANs (adversarial training + minimax game), diffusion models (denoising score matching)
- Distributed training: data parallelism, model parallelism, FSDP/DeepSpeed ZeRO
- GPU optimization: memory hierarchy, quantization (FP16/INT8/INT4), Flash Attention, KV cache
- Research practice: paper reproduction, ablation studies, experiment tracking, technical writing

**Math concepts covered:**

| ML5 (Graduate Level) |
| --- |
| Maximum likelihood estimation (MLE) derivation |
| MAP estimation and connection to regularization |
| Bayesian posterior inference, conjugate priors |
| ELBO and the VAE objective |
| Minimax optimization (GAN objective) |
| Wasserstein distance |
| Forward/reverse diffusion processes |
| Denoising score matching |
| Gradient accumulation and effective batch size |
| Memory-compute tradeoffs in GPU programming |
| Quantization error analysis |

**Level 5 Project: Production AI**

Build something at production quality that demonstrates systems-level thinking. Pick one:

| Project | What You Build | Skills Used |
| --- | --- | --- |
| Paper Reproduction | Reproduce a published paper end-to-end: implement the model, replicate key results, run ablation studies, write a technical report comparing your results to the original. | Research practice, experiment tracking (Lesson 70) |
| Generative Model | Train a VAE, GAN, or diffusion model on a real dataset (faces, art, or molecules). Build an interactive demo for sampling and latent space exploration. | VAEs, GANs, diffusion (Lessons 65-67) |
| Efficient Inference Server | Take a large open model (Llama, Mistral), quantize it (INT4/INT8), optimize with KV cache and Flash Attention, and deploy as an API with benchmarked latency/throughput. | GPU optimization, quantization, distributed systems (Lessons 68-69) |
| Distributed Training Pipeline | Train a model across multiple GPUs using FSDP or DeepSpeed. Benchmark scaling efficiency, write a technical report on communication overhead and optimization strategies. | Distributed training, parallelism (Lesson 68) |

**Deliverables:** Working code on GitHub + technical report (structured like a short paper: intro, methods, experiments, results, discussion) + ablation study with at least 3 variables + 15-minute presentation.

**What's next:** You're ready to contribute to a core AI team. Build a portfolio of reproduced papers and original projects. Contribute to open-source ML projects. Read new papers weekly from arXiv. The field moves fast — the foundation you've built lets you keep up.

---

---
