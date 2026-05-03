## Week 25: Probability Theory & Bayesian Methods

### Lesson 64: Probability Theory & Bayesian Methods

Throughout this curriculum, probability has appeared everywhere — softmax outputs, classification confidence, Bayesian spam filters, probabilistic language modeling. This lesson formalizes the foundations: maximum likelihood estimation, Bayesian inference, and probabilistic thinking that underlies all of modern ML.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 400" xmlns="http://www.w3.org/2000/svg" class="bayesian-update-svg" style="max-width:560px">
<defs>
<style>
.bayesian-title { font-family: Inter, sans-serif; font-size: 16px; font-weight: 600; fill: #1f2937; }
.bayesian-label { font-family: Inter, sans-serif; font-size: 13px; fill: #64748b; }
.bayesian-value { font-family: JetBrains Mono, monospace; font-size: 12px; fill: #3b82f6; }
.bayesian-axis-line { stroke: #e5e7eb; stroke-width: 2; }
.bayesian-tick { stroke: #9ca3af; stroke-width: 1; }
.bayesian-data-point { stroke: #ef4444; stroke-width: 2; }
.prior-curve { stroke: #3b82f6; stroke-width: 2.5; fill: none; stroke-dasharray: 5,5; }
.posterior-curve { stroke: #10b981; stroke-width: 2.5; fill: none; }
@media (prefers-color-scheme: dark) {
  .bayesian-title { fill: #c9d1d9; }
  .bayesian-label { fill: #8b949e; }
  .bayesian-value { fill: #58a6ff; }
  .bayesian-axis-line { stroke: #30363d; }
  .bayesian-tick { stroke: #444c56; }
  .prior-curve { stroke: #58a6ff; }
  .posterior-curve { stroke: #3fb950; }
}
</style>
<marker id="bu-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#3b82f6"/>
</marker>
</defs>

<!-- Title -->
<text x="300" y="25" text-anchor="middle" class="bayesian-title">Bayesian Updating</text>

<!-- Axes -->
<line x1="80" y1="320" x2="550" y2="320" class="bayesian-axis-line"/>
<line x1="80" y1="80" x2="80" y2="320" class="bayesian-axis-line"/>

<!-- X-axis ticks and labels -->
<line x1="80" y1="320" x2="80" y2="328" class="bayesian-tick"/>
<text x="80" y="350" text-anchor="middle" class="bayesian-label">0</text>

<line x1="198" y1="320" x2="198" y2="328" class="bayesian-tick"/>
<text x="198" y="350" text-anchor="middle" class="bayesian-label">1</text>

<line x1="316" y1="320" x2="316" y2="328" class="bayesian-tick"/>
<text x="316" y="350" text-anchor="middle" class="bayesian-label">2</text>

<line x1="434" y1="320" x2="434" y2="328" class="bayesian-tick"/>
<text x="434" y="350" text-anchor="middle" class="bayesian-label">3</text>

<line x1="552" y1="320" x2="552" y2="328" class="bayesian-tick"/>
<text x="552" y="350" text-anchor="middle" class="bayesian-label">4</text>

<!-- Y-axis label -->
<text x="50" y="200" text-anchor="middle" class="bayesian-label" transform="rotate(-90 50 200)">Probability</text>

<!-- Prior distribution (wider, centered at 0) -->
<path d="M 80 310 Q 120 260 160 210 Q 200 160 240 150 Q 280 160 320 210 Q 360 260 400 310" class="prior-curve"/>

<!-- Posterior distribution (narrower, centered at ~2.8) -->
<path d="M 300 310 Q 340 260 380 180 Q 420 120 440 100 Q 460 120 500 180 Q 540 260 560 310" class="posterior-curve"/>

<!-- Data points (small vertical ticks) -->
<line x1="410" y1="315" x2="410" y2="325" class="bayesian-data-point"/>
<line x1="425" y1="315" x2="425" y2="325" class="bayesian-data-point"/>
<line x1="440" y1="315" x2="440" y2="325" class="bayesian-data-point"/>
<line x1="455" y1="315" x2="455" y2="325" class="bayesian-data-point"/>
<line x1="470" y1="315" x2="470" y2="325" class="bayesian-data-point"/>

<!-- Legends -->
<line x1="80" y1="60" x2="110" y2="60" class="prior-curve"/>
<text x="120" y="65" class="bayesian-label">Prior (wider)</text>

<line x1="300" y1="60" x2="330" y2="60" class="posterior-curve"/>
<text x="340" y="65" class="bayesian-label">Posterior (shifted)</text>

<text x="380" y="135" class="bayesian-label" font-size="12">Data points</text>

<!-- Annotations -->
<text x="240" y="120" class="bayesian-value" font-size="11">Shift toward data</text>
<path d="M 250 125 L 280 140" stroke="#3b82f6" stroke-width="1.5" fill="none" marker-end="url(#bu-arrowhead)"/>

</svg>
<div class="diagram-caption">Figure: Figure: Bayesian updating: the posterior combines prior belief with observed data</div>
</div>

**Maximum Likelihood Estimation (MLE)**

In practice, we maximize the **log-likelihood** (products become sums, which is numerically stable):

**Worked Example — MLE for a Gaussian:**

Given data points [2.1, 3.5, 2.8, 3.2, 2.5], find the MLE for the mean μ:

The log-likelihood for a Gaussian: L(μ) = −(n/2)log(2πσ²) − Σ(xᵢ − μ)²/(2σ²)

Taking the derivative and setting to zero: dL/dμ = Σ(xᵢ − μ)/σ² = 0

Solving: μ\_MLE = (1/n)Σxᵢ = (2.1+3.5+2.8+3.2+2.5)/5 = **2.82**

The MLE of the mean is just the sample mean! This is why mean-squared-error loss works — minimizing MSE is equivalent to MLE under Gaussian assumptions.

**MAP — Maximum A Posteriori**

MLE treats all parameter values as equally likely before seeing data. **MAP** adds a *prior* — your belief about likely parameter values before seeing data:

The connection to regularization: if the prior P(θ) is Gaussian (N(0, σ²)), MAP is equivalent to L2 regularization. If the prior is Laplace, MAP is equivalent to L1 regularization. Regularization *is* Bayesian inference with a specific prior — the "penalty term" is literally the log-prior.

**Bayesian Inference — The Full Distribution**

MLE and MAP give point estimates (a single "best" θ). Full Bayesian inference computes the entire **posterior distribution**:

This tells you not just *what* the parameters are, but *how uncertain* you are about them. A model trained on 10 examples should be very uncertain; one trained on 10 million should be confident. Bayesian methods capture this naturally.

**Bayes' Theorem in Practice:**

Posterior ∝ Likelihood × Prior

As you see more data, the likelihood dominates and the prior matters less — your beliefs converge to the truth regardless of where you started (as long as the prior doesn't assign zero probability to the truth).

python

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# MLE for a Gaussian
data = np.array([2.1, 3.5, 2.8, 3.2, 2.5])
mu_mle = np.mean(data)
sigma_mle = np.std(data)
print(f"MLE: μ = {mu_mle:.2f}, σ = {sigma_mle:.2f}")

# Visualize MLE: log-likelihood as a function of μ
mu_range = np.linspace(1, 5, 200)
log_likelihoods = [np.sum(stats.norm.logpdf(data, loc=mu, scale=sigma_mle)) for mu in mu_range]

plt.figure(figsize=(8, 4))
plt.plot(mu_range, log_likelihoods, 'b-')
plt.axvline(mu_mle, color='r', linestyle='--', label=f'MLE μ = {mu_mle:.2f}')
plt.xlabel('μ'); plt.ylabel('Log-Likelihood')
plt.title('Maximum Likelihood Estimation')
plt.legend(); plt.tight_layout()
plt.savefig("mle.png", dpi=100); plt.show()

# MAP: MLE + prior (L2 regularization = Gaussian prior)
lambda_reg = 1.0  # regularization strength = 1/σ²_prior
mu_map = np.sum(data) / (len(data) + lambda_reg)
print(f"MAP with Gaussian prior: μ = {mu_map:.2f} (shrunk toward 0)")

# Bayesian inference: conjugate prior for Gaussian mean
# Prior: N(μ₀=0, σ₀²=4)  →  Posterior: N(μₙ, σₙ²)
mu_0, sigma_0_sq = 0, 4.0
sigma_sq = sigma_mle ** 2  # known data variance
n = len(data)

# Posterior parameters (conjugate update)
sigma_n_sq = 1 / (1/sigma_0_sq + n/sigma_sq)
mu_n = sigma_n_sq * (mu_0/sigma_0_sq + np.sum(data)/sigma_sq)

print(f"\nBayesian posterior: μ = {mu_n:.2f} ± {np.sqrt(sigma_n_sq):.2f}")

# Visualize prior → posterior
x = np.linspace(-3, 6, 300)
prior = stats.norm.pdf(x, mu_0, np.sqrt(sigma_0_sq))
posterior = stats.norm.pdf(x, mu_n, np.sqrt(sigma_n_sq))

plt.figure(figsize=(8, 4))
plt.plot(x, prior, 'b--', label=f'Prior N({mu_0}, {sigma_0_sq})')
plt.plot(x, posterior, 'r-', label=f'Posterior N({mu_n:.2f}, {sigma_n_sq:.2f})')
plt.axvline(mu_mle, color='g', linestyle=':', label=f'MLE = {mu_mle:.2f}')
for d in data:
    plt.axvline(d, color='gray', alpha=0.3, linewidth=0.5)
plt.xlabel('μ'); plt.ylabel('Density')
plt.title('Bayesian Updating: Prior → Posterior')
plt.legend(); plt.tight_layout()
plt.savefig("bayesian_update.png", dpi=100); plt.show()

# The connection: regularization IS Bayesian
print("\n=== Regularization = Bayesian Prior ===")
print("L2 regularization ↔ Gaussian prior N(0, 1/λ)")
print("L1 regularization ↔ Laplace prior")
print("No regularization ↔ Uniform (flat) prior = MLE")
```

**Math Connections (ML4–ML5):**

- ML4: Bayes' theorem, conditional probability, log-likelihood
- ML5: MLE derivation for exponential family; conjugate priors; MAP as regularized MLE; posterior predictive distributions

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Bayesian Statistics — StatQuest | Video (15 min) | <https://www.youtube.com/watch?v=0F0QoMCSKJ4> |
| Think Bayes — Allen Downey | Free textbook | <https://greenteapress.com/wp/think-bayes/> |
| Probabilistic ML — Kevin Murphy | Textbook (draft free) | <https://probml.github.io/pml-book/> |
| Bayesian Methods for Hackers | Interactive book | <https://camdavidsonpilon.github.io/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers/> |
| MLE & MAP — StatQuest | Video (12 min) | <https://www.youtube.com/watch?v=XepXtl9YKwc> |

---
