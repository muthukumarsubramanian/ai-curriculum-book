## Week 30: Research Practice

### Lesson 70: Reproducing a Research Paper

The ultimate test of understanding: take a published paper, implement it from scratch, and reproduce the results. This lesson guides you through the process — from selecting a paper to writing your own technical report. This is the skill that separates someone who *reads about* AI from someone who *does* AI research.

**Choosing a Paper to Reproduce**

Start with a paper that:

- Has open-source code (so you can verify your implementation)
- Uses a dataset you can access
- Has clear, complete method descriptions
- Is within your compute budget

Good first papers: DDPM (diffusion), LoRA, Attention Is All You Need (small-scale), SimCLR (contrastive learning).

**The Reproduction Process**

**Phase 1 — Deep Reading (1-2 days):** Read the paper 3+ times. On each read, answer: what is the exact loss function? What are all the hyperparameters? What data preprocessing is used? Draw the architecture from memory. Write pseudocode for the training loop.

**Phase 2 — Implementation (3-5 days):** Implement from scratch, consulting the paper (not the authors' code). Build incrementally:

1. Data loading and preprocessing
2. Model architecture
3. Training loop with the paper's exact hyperparameters
4. Evaluation metrics

Only look at the reference code when you're stuck on a specific implementation detail.

**Phase 3 — Training & Debugging (2-3 days):** Train your model. Compare loss curves to the paper. If results differ significantly, investigate:

- Are hyperparameters exactly right?
- Is data preprocessing identical?
- Are there implementation bugs? (Unit test individual components)

**Phase 4 — Ablation Studies:** An **ablation study** removes or changes one component at a time to measure its contribution. "What happens if we remove dropout? What if we halve the learning rate? What if we use ReLU instead of GELU?" This reveals which design decisions actually matter.

**Experiment Tracking with Weights & Biases (W&B)**

Never train a model without tracking the experiment. Log: hyperparameters, loss curves, evaluation metrics, sample outputs, system metrics (GPU utilization, memory). W&B provides free cloud dashboards for comparing runs.

python

```python
# Experiment tracking setup (simplified — use W&B in practice)
import json
from datetime import datetime

class ExperimentTracker:
    def __init__(self, name, hyperparams):
        self.name = name
        self.hyperparams = hyperparams
        self.metrics = []
        self.start_time = datetime.now().isoformat()

    def log(self, step, **kwargs):
        self.metrics.append({"step": step, **kwargs})

    def save(self, path="experiment_log.json"):
        record = {
            "name": self.name,
            "start_time": self.start_time,
            "hyperparams": self.hyperparams,
            "metrics": self.metrics,
        }
        with open(path, 'w') as f:
            json.dump(record, f, indent=2)
        print(f"Experiment saved: {len(self.metrics)} logged steps")

# Usage
tracker = ExperimentTracker(
    name="DDPM reproduction v1",
    hyperparams={
        "model": "UNet",
        "T": 1000,
        "lr": 1e-4,
        "batch_size": 128,
        "epochs": 100,
        "beta_schedule": "linear",
        "beta_start": 1e-4,
        "beta_end": 0.02,
    }
)

# Simulate training loop
import numpy as np
for epoch in range(10):
    train_loss = 0.5 * np.exp(-epoch * 0.3) + 0.05 * np.random.randn()
    val_loss = train_loss + 0.02 + 0.03 * np.random.randn()
    fid_score = 200 * np.exp(-epoch * 0.2) + 10

    tracker.log(epoch, train_loss=train_loss, val_loss=val_loss, fid_score=fid_score)
    print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, FID={fid_score:.1f}")

tracker.save()

# Ablation study template
print("\n=== Ablation Study Results ===")
ablations = [
    ("Full model (baseline)", 15.2, 95.3),
    ("Without dropout", 18.7, 93.1),
    ("Without batch norm", 22.4, 91.8),
    ("Half learning rate", 16.1, 94.9),
    ("ReLU instead of GELU", 16.5, 94.5),
    ("Without warmup", 19.3, 93.7),
]

print(f"{'Configuration':<30} {'FID ↓':>8} {'IS ↑':>8}")
print("-" * 48)
for name, fid, inception in ablations:
    print(f"{name:<30} {fid:>8.1f} {inception:>8.1f}")
```

**Writing Your Technical Report**

Structure your report like a mini-paper:

1. **Introduction**: What paper did you reproduce? Why?
2. **Method**: Your implementation details — what matched the paper, what differed
3. **Results**: Training curves, final metrics, comparison to paper's reported numbers
4. **Ablation studies**: What you learned by changing components
5. **Challenges**: What was harder than expected? What bugs did you encounter?
6. **Conclusion**: Did you successfully reproduce? What would you do differently?

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Papers With Code — Reproducibility | Reproductions | <https://paperswithcode.com> |
| Weights & Biases — Free Tier | Experiment tracking | <https://wandb.ai> |
| ML Reproducibility Checklist | Checklist | <https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf> |
| How to Read a Paper — S. Keshav | Guide | <https://svr-sk818-web.cl.cam.ac.uk/keshav/wiki/index.php/HTRAP> |
| Yannic Kilcher — Paper Explanations | YouTube | <https://www.youtube.com/@YannicKilcher> |

**Level 5 Project:** Reproduce a research paper end-to-end:

1. Select a paper with open-source reference code
2. Implement from scratch in PyTorch (consulting paper, not reference code)
3. Train and reproduce the main results (within 10% of reported metrics)
4. Run at least 3 ablation studies
5. Track all experiments with W&B or equivalent
6. Write a 5-page technical report
7. Present: explain the paper, your implementation, and what you learned

---

