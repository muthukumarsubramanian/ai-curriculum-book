## Week 19–20: Calculus, Backpropagation & Deep Neural Networks

### Lesson 54: Derivatives — The Math of Change

Derivatives are the mathematical tool that makes neural networks learnable. A derivative tells you: *if I nudge this input a tiny bit, how much does the output change?* In AI, "this input" is a weight, and "the output" is the loss. The derivative tells you exactly which direction to adjust each weight to make the model better — that is gradient descent.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 400" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="gd-arrow" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#ef4444"/>
        </marker>
        <marker id="gd-arrow-gray" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#64748b"/>
        </marker>
        <style>
          .gd-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .gd-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .gd-axis { stroke: #64748b; stroke-width: 1.5; }
          @media (prefers-color-scheme: dark) {
            .gd-label { fill: #94a3b8;         .gd-title { fill: #e2e8f0; }
      }
            .gd-title { fill: #e2e8f0; }
            .gd-axis { stroke: #94a3b8; }
          }
        </style>
      </defs>

      <rect width="560" height="400" fill="white"/>

      <!-- Title -->
      <text x="280" y="28" text-anchor="middle" class="gd-title">Gradient Descent Optimization</text>

      <!-- Axes -->
      <line x1="60" y1="320" x2="500" y2="320" class="gd-axis"/>
      <line x1="60" y1="50" x2="60" y2="330" class="gd-axis"/>
      <!-- Axis arrowheads -->
      <polygon points="500,316 510,320 500,324" fill="#64748b"/>
      <polygon points="56,50 60,40 64,50" fill="#64748b"/>

      <!-- Axis labels -->
      <text x="480" y="340" text-anchor="middle" class="gd-label" font-size="13px">weights</text>
      <text x="22" y="185" text-anchor="middle" class="gd-label" font-size="13px" transform="rotate(-90,22,185)">loss</text>

      <!-- Loss curve: parabola M 80 300 Q 280 40 480 300 -->
      <path d="M 80 300 Q 280 40 480 300"
            fill="none" stroke="#3b82f6" stroke-width="3"/>

      <!-- Gradient descent step points -->
      <!-- Step 0: ~(120, 270) on curve -->
      <!-- Step 1: ~(200, 165) on curve -->
      <!-- Step 2: ~(260, 110) on curve -->
      <!-- Step 3: ~(300, 82) near minimum -->

      <!-- Arrows between steps (showing movement) -->
      <line x1="120" y1="270" x2="196" y2="169"
            stroke="#ef4444" stroke-width="2"
            marker-end="url(#gd-arrow)"/>
      <line x1="200" y1="165" x2="256" y2="114"
            stroke="#ef4444" stroke-width="2"
            marker-end="url(#gd-arrow)"/>
      <line x1="260" y1="110" x2="297" y2="84"
            stroke="#ef4444" stroke-width="2"
            marker-end="url(#gd-arrow)"/>

      <!-- Step circles -->
      <circle cx="120" cy="270" r="6" fill="#ef4444"/>
      <circle cx="200" cy="165" r="6" fill="#ef4444"/>
      <circle cx="260" cy="110" r="6" fill="#ef4444"/>
      <circle cx="300" cy="82" r="7" fill="#f59e0b" stroke="#d97706" stroke-width="2"/>

      <!-- Tangent line at step 2 (around x=200, slope ~negative) -->
      <line x1="155" y1="200" x2="255" y2="130"
            stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,3" opacity="0.7"/>
      <text x="148" y="215" class="gd-label" font-size="10px" fill="#64748b">tangent (gradient)</text>

      <!-- Start label -->
      <text x="120" y="260" text-anchor="middle" class="gd-label" dy="-12" font-size="11px" font-weight="bold" fill="#ef4444">Start</text>

      <!-- Min label -->
      <text x="300" y="72" text-anchor="middle" class="gd-label" font-size="11px" font-weight="bold" fill="#d97706">Min</text>

      <!-- Bottom legend box -->
      <rect x="60" y="332" width="480" height="58" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>
      <!-- Gradient legend item -->
      <line x1="75" y1="351" x2="100" y2="351" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,3"/>
      <text x="107" y="355" class="gd-label" font-size="11px">Tangent = gradient magnitude</text>
      <!-- Step direction -->
      <line x1="75" y1="371" x2="100" y2="371" stroke="#ef4444" stroke-width="2" marker-end="url(#gd-arrow)"/>
      <text x="107" y="375" class="gd-label" font-size="11px">Step direction (−gradient × learning rate)</text>
      <!-- Weight update note -->
      <text x="350" y="355" class="gd-label" font-size="11px">w ← w − α · ∇L(w)</text>
      <circle cx="350" cy="370" r="5" fill="#f59e0b" stroke="#d97706" stroke-width="1.5"/>
      <text x="362" y="375" class="gd-label" font-size="11px">Minimum (convergence)</text>
    </svg>
<div class="diagram-caption">Figure: Figure: Gradient descent iteratively moves weights in the direction that reduces loss</div>
</div>

**What Is a Derivative?**

The derivative of a function f(x) at a point is the slope of the curve at that point:

f'(x) = lim(h→0) [f(x+h) − f(x)] / h

Geometrically, it's the slope of the tangent line. If f'(x) > 0, the function is increasing. If f'(x) < 0, it's decreasing. If f'(x) = 0, you're at a flat point — a potential minimum, maximum, or saddle point.

**Essential Derivatives for AI:**
- d/dx(x²) = 2x — the loss function for linear regression is quadratic
- d/dx(eˣ) = eˣ — appears in softmax and sigmoid
- d/dx(ln x) = 1/x — appears in cross-entropy loss
- d/dx(max(0, x)) = 0 if x < 0, 1 if x > 0 — the ReLU derivative

**Worked Example — Gradient Descent on a Simple Loss:**

Suppose Loss(w) = (w − 3)² + 1. The minimum is at w = 3 where Loss = 1.

dLoss/dw = 2(w − 3)

Starting at w = 0 with learning rate α = 0.1:
- Step 1: gradient = 2(0 − 3) = −6 → w = 0 − 0.1(−6) = 0.6
- Step 2: gradient = 2(0.6 − 3) = −4.8 → w = 0.6 − 0.1(−4.8) = 1.08
- Step 3: gradient = 2(1.08 − 3) = −3.84 → w = 1.08 − 0.1(−3.84) = 1.464

Each step moves closer to w = 3. The gradient is negative (pointing left = downhill), so we subtract it (move right).

**Partial Derivatives and the Gradient Vector**

With multiple variables, the **partial derivative** ∂f/∂xᵢ tells you how f changes when only xᵢ changes (all others held fixed). A neural network with 1000 weights needs 1000 partial derivatives — one per weight. The **gradient vector** collects all of them:

∇f = [∂f/∂x₁, ∂f/∂x₂, …, ∂f/∂xₙ]

This vector points in the direction of steepest *ascent*. To minimize loss, go the opposite way: **w_new = w_old − α × ∇Loss**.

**The Adam Optimizer — Adaptive Learning Rates**

A fixed learning rate α is fragile: too large overshoots, too small converges painfully. The **Adam** optimizer adapts α per parameter by tracking two running averages: the mean of recent gradients (momentum) and the mean of recent squared gradients (how noisy this parameter is). Parameters with consistently large gradients get smaller learning rates; parameters with small, noisy gradients get larger ones.

**Critical Points and Saddle Points**

A critical point is where ∇f = **0**. It could be a minimum, maximum, or **saddle point** — a point that's a minimum in some directions but a maximum in others. In high-dimensional spaces (a neural network with millions of weights), saddle points vastly outnumber local minima. This was once thought to be a problem, but in practice, SGD's noise helps escape saddle points effectively.

```python
import numpy as np
import matplotlib.pyplot as plt

# Gradient descent on Loss(w) = (w - 3)^2 + 1
def loss(w):
    return (w - 3)**2 + 1

def grad(w):
    return 2 * (w - 3)

w = 0.0
lr = 0.1
history = [w]

for step in range(30):
    w = w - lr * grad(w)
    history.append(w)

# Plot convergence
w_range = np.linspace(-1, 5, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(w_range, loss(w_range), 'b-', label='Loss(w)')
ax1.plot(history, [loss(w) for w in history], 'ro-', markersize=4, label='GD path')
ax1.set_xlabel('w'); ax1.set_ylabel('Loss'); ax1.legend(); ax1.set_title('Gradient Descent')

ax2.plot(range(len(history)), [loss(w) for w in history], 'g-o', markersize=4)
ax2.set_xlabel('Step'); ax2.set_ylabel('Loss'); ax2.set_title('Loss Over Steps')
plt.tight_layout()
plt.savefig("gradient_descent.png", dpi=100)
plt.show()
print(f"Final w = {history[-1]:.6f}, Loss = {loss(history[-1]):.6f}")

# Partial derivatives in 2D
def loss_2d(w1, w2):
    return (w1 - 2)**2 + (w2 + 1)**2 + 3

# Gradient: [2(w1-2), 2(w2+1)]
w = np.array([0.0, 0.0])
lr = 0.1
path = [w.copy()]

for _ in range(30):
    g = np.array([2*(w[0]-2), 2*(w[1]+1)])
    w = w - lr * g
    path.append(w.copy())

path = np.array(path)
print(f"Converged to w = {path[-1]}, Loss = {loss_2d(*path[-1]):.4f}")  # ~[2, -1], Loss=3

# Comparing learning rates
fig, ax = plt.subplots(figsize=(8, 5))
for lr_test in [0.01, 0.1, 0.3, 0.5]:
    w_test = 0.0
    losses = []
    for _ in range(50):
        losses.append(loss(w_test))
        w_test = w_test - lr_test * grad(w_test)
    ax.plot(losses, label=f'lr={lr_test}')
ax.set_xlabel('Step'); ax.set_ylabel('Loss')
ax.set_title('Effect of Learning Rate'); ax.legend()
plt.tight_layout()
plt.savefig("learning_rates.png", dpi=100)
plt.show()

# Saddle point visualization
from mpl_toolkits.mplot3d import Axes3D
x = np.linspace(-2, 2, 100)
y = np.linspace(-2, 2, 100)
X, Y = np.meshgrid(x, y)
Z = X**2 - Y**2  # saddle function

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, cmap='coolwarm', alpha=0.7)
ax.set_title("Saddle Point: f(x,y) = x² − y²")
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('f(x,y)')
plt.savefig("saddle_point.png", dpi=100)
plt.show()
```

**Math Connections (ML3–ML4):**
- ML3: Derivative as slope of a curve; power rule d/dx(xⁿ) = nxⁿ⁻¹; gradient descent as "walk downhill"
- ML4: Partial derivatives and the gradient vector; Adam optimizer and adaptive learning rates; critical points, saddle points, and the loss landscape topology

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Essence of Calculus — 3Blue1Brown | Video series (12 videos) | https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr |
| Gradient Descent — 3Blue1Brown | Video (21 min) | https://www.youtube.com/watch?v=IHZwWFHWa-w |
| Derivatives — Khan Academy | Full course | https://www.khanacademy.org/math/calculus-1/cs1-derivatives-definition-and-basic-rules |
| Multivariable Calculus — Khan Academy | Full course | https://www.khanacademy.org/math/multivariable-calculus |
| Andrej Karpathy — Micrograd | Video (2.5 hrs) | https://www.youtube.com/watch?v=VMj-3S1tku0 |
| Calculus for ML — DeepLearning.AI | Course (audit free) | https://www.coursera.org/learn/machine-learning-calculus |

---

### Lesson 55: Backpropagation — The Chain Rule Powers All of AI

Backpropagation is the algorithm that makes deep learning possible. It computes the gradient of the loss with respect to *every* weight in a neural network — potentially millions of weights — in a single backward pass through the network. The entire algorithm rests on one calculus rule: the **chain rule**.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 410" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="bp-arrow-blue" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#3b82f6"/>
        </marker>
        <marker id="bp-arrow-red" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#ef4444"/>
        </marker>
        <style>
          .bp-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .bp-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .bp-node { stroke-width: 2; }
          @media (prefers-color-scheme: dark) {
            .bp-label { fill: #94a3b8;         .bp-title { fill: #e2e8f0; }
      }
            .bp-title { fill: #e2e8f0; }
          }
        </style>
      </defs>

      <rect width="560" height="410" fill="white"/>

      <!-- Title -->
      <text x="280" y="28" text-anchor="middle" class="bp-title">Backpropagation</text>

      <!-- Single "Forward pass" label centered at top -->
      <text x="280" y="50" text-anchor="middle" class="bp-label" font-size="11px" fill="#3b82f6">&#x2192; Forward pass</text>
      <text x="280" y="65" text-anchor="middle" class="bp-label" font-size="11px" fill="#ef4444">&#x2190; Backward pass</text>

      <!-- Layer columns: Input(x=80), Hidden1(x=200), Hidden2(x=320), Output(x=440) -->
      <!-- Layer labels -->
      <text x="80" y="95" text-anchor="middle" class="bp-label" font-size="11px" font-weight="bold">Input</text>
      <text x="200" y="95" text-anchor="middle" class="bp-label" font-size="11px" font-weight="bold">Hidden 1</text>
      <text x="320" y="95" text-anchor="middle" class="bp-label" font-size="11px" font-weight="bold">Hidden 2</text>
      <text x="440" y="95" text-anchor="middle" class="bp-label" font-size="11px" font-weight="bold">Output</text>

      <!-- Input nodes (3 nodes) -->
      <circle cx="80" cy="145" r="18" fill="#dbeafe" stroke="#3b82f6" class="bp-node"/>
      <circle cx="80" cy="205" r="18" fill="#dbeafe" stroke="#3b82f6" class="bp-node"/>
      <circle cx="80" cy="265" r="18" fill="#dbeafe" stroke="#3b82f6" class="bp-node"/>
      <text x="80" y="149" text-anchor="middle" class="bp-label" font-size="10px">x₁</text>
      <text x="80" y="209" text-anchor="middle" class="bp-label" font-size="10px">x₂</text>
      <text x="80" y="269" text-anchor="middle" class="bp-label" font-size="10px">x₃</text>

      <!-- Hidden layer 1 nodes (4 nodes) -->
      <circle cx="200" cy="125" r="18" fill="#e0e7ff" stroke="#6366f1" class="bp-node"/>
      <circle cx="200" cy="185" r="18" fill="#e0e7ff" stroke="#6366f1" class="bp-node"/>
      <circle cx="200" cy="245" r="18" fill="#e0e7ff" stroke="#6366f1" class="bp-node"/>
      <circle cx="200" cy="305" r="18" fill="#e0e7ff" stroke="#6366f1" class="bp-node"/>

      <!-- Hidden layer 2 nodes (3 nodes) -->
      <circle cx="320" cy="145" r="18" fill="#ede9fe" stroke="#8b5cf6" class="bp-node"/>
      <circle cx="320" cy="225" r="18" fill="#ede9fe" stroke="#8b5cf6" class="bp-node"/>
      <circle cx="320" cy="305" r="18" fill="#ede9fe" stroke="#8b5cf6" class="bp-node"/>

      <!-- Output node (1 node) -->
      <circle cx="440" cy="205" r="20" fill="#d1fae5" stroke="#10b981" class="bp-node"/>
      <text x="440" y="209" text-anchor="middle" class="bp-label" font-size="10px">ŷ</text>

      <!-- Forward arrows (blue): Input -> Hidden1 (sample connections) -->
      <line x1="98" y1="145" x2="182" y2="130" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="98" y1="145" x2="182" y2="190" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="98" y1="205" x2="182" y2="188" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="98" y1="205" x2="182" y2="250" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="98" y1="265" x2="182" y2="248" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="98" y1="265" x2="182" y2="308" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>

      <!-- Forward arrows (blue): Hidden1 -> Hidden2 -->
      <line x1="218" y1="128" x2="302" y2="148" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="218" y1="188" x2="302" y2="228" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="218" y1="248" x2="302" y2="228" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="218" y1="308" x2="302" y2="308" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="218" y1="128" x2="302" y2="308" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.35"/>

      <!-- Forward arrows (blue): Hidden2 -> Output -->
      <line x1="338" y1="148" x2="420" y2="208" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="338" y1="228" x2="420" y2="208" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>
      <line x1="338" y1="308" x2="420" y2="212" stroke="#3b82f6" stroke-width="1.5" marker-end="url(#bp-arrow-blue)" opacity="0.7"/>

      <!-- Loss box -->
      <rect x="475" y="185" width="65" height="40" rx="5" fill="#fee2e2" stroke="#fca5a5" stroke-width="1.5"/>
      <text x="507" y="201" text-anchor="middle" class="bp-label" font-size="10px" fill="#dc2626">Loss</text>
      <text x="507" y="216" text-anchor="middle" class="bp-label" font-size="10px" fill="#dc2626">L(ŷ, y)</text>
      <line x1="460" y1="205" x2="474" y2="205" stroke="#64748b" stroke-width="1.5" marker-end="url(#bp-arrow-blue)"/>

      <!-- Backward arrows (red): Output -> Hidden2 -->
      <line x1="420" y1="218" x2="340" y2="155" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>
      <line x1="420" y1="215" x2="340" y2="235" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>

      <!-- Backward arrows (red): Hidden2 -> Hidden1 -->
      <line x1="302" y1="155" x2="222" y2="135" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>
      <line x1="302" y1="235" x2="222" y2="255" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>

      <!-- Backward arrows (red): Hidden1 -> Input -->
      <line x1="182" y1="135" x2="100" y2="148" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>
      <line x1="182" y1="255" x2="100" y2="258" stroke="#ef4444" stroke-width="1.5" marker-end="url(#bp-arrow-red)" opacity="0.7" stroke-dasharray="4,2"/>

      <!-- Legend box: 2 lines, taller -->
      <rect x="50" y="340" width="460" height="55" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>
      <!-- Line 1 (y=357): blue forward -->
      <line x1="68" y1="357" x2="92" y2="357" stroke="#3b82f6" stroke-width="2" marker-end="url(#bp-arrow-blue)"/>
      <text x="100" y="361" class="bp-label" font-size="11px">Forward pass: data flows through network</text>
      <!-- Line 2 (y=377): red backward -->
      <line x1="68" y1="377" x2="92" y2="377" stroke="#ef4444" stroke-width="2" stroke-dasharray="4,2" marker-end="url(#bp-arrow-red)"/>
      <text x="100" y="381" class="bp-label" font-size="11px">Backward pass: error gradients flow back</text>
    </svg>
<div class="diagram-caption">Figure: Figure: Backpropagation computes gradients layer by layer to update network weights</div>
</div>

**The Chain Rule**

If y = f(g(x)), then:

dy/dx = f'(g(x)) × g'(x)

Differentiate the outer function, then multiply by the derivative of the inner. This chains together: for y = f(g(h(x))):

dy/dx = f'(g(h(x))) × g'(h(x)) × h'(x)

A neural network is exactly this: a long chain of composed functions (layers). Backpropagation applies the chain rule systematically from the output back to the input.

**Worked Example — Backprop Through a 2-Layer Network:**

Consider a tiny network: input x = 2.0, one hidden neuron, one output, MSE loss, target y = 1.0.

Forward pass:
- h = w₁ × x = 0.5 × 2.0 = 1.0 (hidden neuron, no activation for simplicity)
- ŷ = w₂ × h = 0.8 × 1.0 = 0.8 (output)
- Loss = (ŷ − y)² = (0.8 − 1.0)² = 0.04

Backward pass (apply chain rule from output to input):
- ∂Loss/∂ŷ = 2(ŷ − y) = 2(0.8 − 1.0) = −0.4
- ∂ŷ/∂w₂ = h = 1.0, so **∂Loss/∂w₂** = −0.4 × 1.0 = **−0.4**
- ∂ŷ/∂h = w₂ = 0.8, so ∂Loss/∂h = −0.4 × 0.8 = −0.32
- ∂h/∂w₁ = x = 2.0, so **∂Loss/∂w₁** = −0.32 × 2.0 = **−0.64**

Update weights (lr = 0.1):
- w₂_new = 0.8 − 0.1 × (−0.4) = 0.84
- w₁_new = 0.5 − 0.1 × (−0.64) = 0.564

**The Computational Graph**

Backpropagation works on a **computational graph**: a directed acyclic graph where each node is an operation (add, multiply, ReLU, etc.). The forward pass flows left-to-right computing values. The backward pass flows right-to-left computing gradients. At each node, the local gradient is computed and multiplied by the upstream gradient — that's the chain rule.

**The Vanishing Gradient Problem**

If each layer multiplies the gradient by a factor less than 1, the gradients shrink exponentially. The sigmoid function's maximum derivative is 0.25. After 10 layers: 0.25¹⁰ ≈ 0.000001. Early layers receive almost zero gradient and barely learn.

**Solutions that revolutionized deep learning:**
- **ReLU activation**: derivative is exactly 0 or 1. No shrinking for positive inputs.
- **Residual connections**: output = f(x) + x. The gradient flows directly through the "+" operation, bypassing the layer. This is why ResNets can train 100+ layers.
- **Normalization** (batch norm, layer norm): keeps activations in a reasonable range, preventing extreme gradient values.

```python
import numpy as np
import torch

# Manual backprop — 2-layer network
x = 2.0; y_true = 1.0
w1 = 0.5; w2 = 0.8; lr = 0.1

print("=== Manual Backpropagation ===")
for step in range(10):
    # Forward
    h = w1 * x
    y_hat = w2 * h
    loss = (y_hat - y_true) ** 2

    # Backward (chain rule)
    dL_dy = 2 * (y_hat - y_true)
    dL_dw2 = dL_dy * h
    dL_dh = dL_dy * w2
    dL_dw1 = dL_dh * x

    # Update
    w1 -= lr * dL_dw1
    w2 -= lr * dL_dw2

    if step < 3 or step == 9:
        print(f"Step {step}: loss={loss:.6f}, w1={w1:.4f}, w2={w2:.4f}")

# Verify with PyTorch autograd
print("\n=== PyTorch Autograd Verification ===")
w1_t = torch.tensor(0.5, requires_grad=True)
w2_t = torch.tensor(0.8, requires_grad=True)
x_t = torch.tensor(2.0)
y_t = torch.tensor(1.0)

h_t = w1_t * x_t
y_hat_t = w2_t * h_t
loss_t = (y_hat_t - y_t) ** 2
loss_t.backward()

print(f"PyTorch dL/dw1 = {w1_t.grad:.4f}")  # should match manual: -0.64
print(f"PyTorch dL/dw2 = {w2_t.grad:.4f}")  # should match manual: -0.40

# Vanishing gradient demonstration
print("\n=== Vanishing Gradient Demo ===")
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

# Max sigmoid derivative is 0.25 (at x=0)
print(f"Sigmoid derivative at x=0: {sigmoid_deriv(0):.4f}")  # 0.25

# After N layers, gradient is multiplied by 0.25^N
for n_layers in [5, 10, 20, 50]:
    gradient_factor = 0.25 ** n_layers
    print(f"{n_layers} sigmoid layers: gradient × {gradient_factor:.2e}")

# ReLU doesn't vanish
def relu_deriv(x):
    return (x > 0).astype(float)

# With ReLU, gradient is multiplied by 1 for positive activations
activations = np.random.randn(50)  # random pre-activations
relu_grads = relu_deriv(activations)
product = np.prod(relu_grads[relu_grads > 0])  # only count active neurons
print(f"\nReLU: active neurons pass gradient = 1.0 (no shrinking)")
```

**Math Connections (ML3–ML4):**
- ML3: Chain rule for composed functions; derivative of common functions (power, exponential, logarithm)
- ML4: Chain rule in multiple dimensions producing Jacobian matrices; vanishing/exploding gradients as eigenvalue analysis; automatic differentiation as computational graph traversal; residual connections as gradient highways

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Backpropagation Calculus — 3Blue1Brown | Video (14 min) | https://www.youtube.com/watch?v=tIeHLnjs5U8 |
| Backpropagation — Andrej Karpathy | Video (lecture) | https://www.youtube.com/watch?v=VMj-3S1tku0 |
| Chain Rule — Khan Academy | Interactive | https://www.khanacademy.org/math/ap-calculus-ab/ab-differentiation-2-new/ab-3-1a/v/chain-rule-introduction |
| CS231n — Backpropagation | Lecture notes | https://cs231n.stanford.edu |
| Calculus on Computational Graphs — Chris Olah | Blog | https://colah.github.io/posts/2015-08-Backprop |
| Micrograd — from scratch | Code repository | https://github.com/karpathy/micrograd |

---

### Lesson 56: Implement a Neural Network from Scratch

This lesson is where everything comes together. You will build a complete neural network using only numpy — no PyTorch, no TensorFlow. Every matrix multiplication, every activation, every gradient will be computed by code you write. By the end, you'll have a model that classifies handwritten digits with over 95% accuracy, and you'll understand exactly *why* every line of code exists.

**Architecture: Input → Hidden (ReLU) → Output (Softmax)**

For MNIST digit classification:
- Input: 784 features (28×28 pixel images, flattened)
- Hidden layer: 128 neurons with ReLU activation
- Output layer: 10 neurons with softmax (one per digit 0–9)

**Softmax — From Raw Scores to Probabilities**

The output layer produces raw scores (logits) **z** = [z₀, z₁, …, z₉]. Softmax converts them to probabilities:

σ(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ

**Worked Example:** If logits = [2.0, 1.0, 0.1]:
- e² = 7.389, e¹ = 2.718, e⁰·¹ = 1.105
- Sum = 11.212
- Probabilities = [0.659, 0.242, 0.099] — they sum to 1.0

The exponential ensures all values are positive. The division normalizes them to a distribution.

**Cross-Entropy Loss**

For a true label y (one-hot) and predicted probabilities p:

Loss = −Σᵢ yᵢ log(pᵢ)

Since y is one-hot (only one entry is 1), this simplifies to Loss = −log(p_correct). If the model assigns probability 0.9 to the correct class: Loss = −log(0.9) = 0.105. If probability 0.01: Loss = −log(0.01) = 4.605. Low confidence in the correct answer = high loss.

**The Beautiful Gradient**

The combined gradient of softmax + cross-entropy simplifies to:

∂Loss/∂z = **p** − **y** (predicted probability minus true label)

This is one of the most elegant results in ML math. If the model predicts [0.7, 0.2, 0.1] and the true label is [1, 0, 0], the gradient is [−0.3, 0.2, 0.1] — push the correct class up, push wrong classes down.

**Weight Initialization — Breaking Symmetry**

If all weights start at zero, every neuron computes the same thing and receives the same gradient — they all learn identically (symmetry problem). **Xavier initialization** solves this: w ~ N(0, 1/√n) where n = number of inputs. This keeps the variance of activations stable across layers, preventing them from exploding or vanishing before training even begins.

```python
import numpy as np

# ========================================
# FULL NEURAL NETWORK FROM SCRATCH
# ========================================

class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        # Xavier initialization
        self.W1 = np.random.randn(input_size, hidden_size) / np.sqrt(input_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size) / np.sqrt(hidden_size)
        self.b2 = np.zeros(output_size)

    def relu(self, z):
        return np.maximum(0, z)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # subtract max for stability
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1          # linear layer 1
        self.a1 = self.relu(self.z1)              # ReLU activation
        self.z2 = self.a1 @ self.W2 + self.b2    # linear layer 2
        self.probs = self.softmax(self.z2)        # softmax output
        return self.probs

    def cross_entropy_loss(self, probs, y_onehot):
        m = y_onehot.shape[0]
        log_probs = -np.log(probs + 1e-8)  # add epsilon to prevent log(0)
        loss = np.sum(y_onehot * log_probs) / m
        return loss

    def backward(self, X, y_onehot, lr=0.01):
        m = X.shape[0]

        # Output layer gradient: the beautiful p - y
        dz2 = (self.probs - y_onehot) / m
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)

        # Hidden layer gradient: chain rule through ReLU
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(float)  # ReLU derivative
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        # Update weights
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

# ========================================
# TRAINING ON MNIST
# ========================================
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Load MNIST
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X = mnist.data / 255.0   # normalize to [0, 1]
y = mnist.target.astype(int)

# One-hot encode labels
y_onehot = np.zeros((len(y), 10))
y_onehot[np.arange(len(y)), y] = 1

X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2)
y_test_labels = np.argmax(y_test, axis=1)

# Train
nn = NeuralNetwork()
losses = []

for epoch in range(20):
    probs = nn.forward(X_train)
    loss = nn.cross_entropy_loss(probs, y_train)
    nn.backward(X_train, y_train, lr=0.5)
    losses.append(loss)

    if epoch % 5 == 0:
        acc = (nn.predict(X_test) == y_test_labels).mean()
        print(f"Epoch {epoch}: loss={loss:.4f}, test_acc={acc:.4f}")

# Final accuracy
final_acc = (nn.predict(X_test) == y_test_labels).mean()
print(f"\nFinal test accuracy: {final_acc:.4f}")  # typically >96%
```

**Math Connections (ML3–ML4):**
- ML3: Matrix multiplication as the core operation of neural networks; ReLU as a piecewise linear function
- ML4: Softmax as exponential normalization; cross-entropy gradient derivation (p − y); Xavier initialization from variance analysis; the complete chain of gradients through a multi-layer network

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Andrej Karpathy — Zero to Hero (full series) | Video playlist | https://karpathy.ai/zero-to-hero.html |
| Neural Networks from Scratch in Python | Book (free chapters) | https://nnfs.io |
| MNIST Dataset | Dataset | https://yann.lecun.com/exdb/mnist |
| Numpy Neural Network Tutorial | Blog | https://victorzhou.com/blog/intro-to-neural-networks |
| CS231n Assignments | Code exercises | https://cs231n.stanford.edu |
| MIT Deep Learning | Full course | https://introtodeeplearning.mit.edu |

---

### Lesson 57: Deep Neural Network Architectures I

Convolutional Neural Networks (CNNs) are the architecture that gave machines the ability to see. Before CNNs, image classification required hand-crafted features. CNNs learn their own features directly from pixels — edges in early layers, textures in middle layers, object parts in deep layers. This lesson covers the convolution operation, pooling, and the architectural breakthroughs (batch normalization, residual connections, dropout) that enabled training networks hundreds of layers deep.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 350" xmlns="http://www.w3.org/2000/svg" class="cnn-svg" style="max-width:560px">
<defs>
  <marker id="cnn-arrowhead-muted" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#64748b"/>
  </marker>
</defs>
<style>
  .cnn-layer { stroke: #3b82f6; stroke-width: 2; fill: #dbeafe; }
  .cnn-layer-conv { fill: #dbeafe; }
  .cnn-layer-pool { fill: #dcfce7; }
  .cnn-layer-fc { fill: #fce7f3; }
  .cnn-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #1e293b; font-weight: 500; }
  .cnn-arrow { stroke: #64748b; stroke-width: 2; marker-end: url(#cnn-arrowhead-muted); }
  .cnn-desc { font-family: 'JetBrains Mono', monospace; font-size: 10px; fill: #475569; }
  @media (prefers-color-scheme: dark) {
    .cnn-label { fill: #e2e8f0;         .cnn-desc { fill: #94a3b8; }
      }
    .cnn-desc { fill: #cbd5e1; }
  }
</style>
<text x="280" y="25" class="cnn-label" font-size="14" font-weight="600" text-anchor="middle">CNN Architecture Flow</text>
<!-- Input -->
<rect x="20" y="70" width="50" height="50" class="cnn-layer cnn-layer-conv" />
<text x="45" y="100" class="cnn-label" text-anchor="middle" font-size="11">Input</text>
<text x="45" y="115" class="cnn-desc" text-anchor="middle">32×32</text>
<line x1="70" y1="95" x2="98" y2="95" class="cnn-arrow" />
<!-- Conv+ReLU 1 -->
<rect x="100" y="60" width="50" height="70" class="cnn-layer cnn-layer-conv" />
<text x="125" y="93" class="cnn-label" text-anchor="middle" font-size="10">Conv</text>
<text x="125" y="107" class="cnn-label" text-anchor="middle" font-size="10">ReLU</text>
<text x="125" y="122" class="cnn-desc" text-anchor="middle">32×32</text>
<line x1="150" y1="95" x2="178" y2="95" class="cnn-arrow" />
<!-- Pool 1 -->
<rect x="180" y="80" width="45" height="30" class="cnn-layer cnn-layer-pool" stroke="#10b981" />
<text x="202" y="100" class="cnn-label" text-anchor="middle" font-size="10">Pool</text>
<text x="202" y="117" class="cnn-desc" text-anchor="middle">16×16</text>
<line x1="225" y1="95" x2="253" y2="95" class="cnn-arrow" />
<!-- Conv+ReLU 2 -->
<rect x="255" y="60" width="50" height="70" class="cnn-layer cnn-layer-conv" />
<text x="280" y="93" class="cnn-label" text-anchor="middle" font-size="10">Conv</text>
<text x="280" y="107" class="cnn-label" text-anchor="middle" font-size="10">ReLU</text>
<text x="280" y="122" class="cnn-desc" text-anchor="middle">16×16</text>
<line x1="305" y1="95" x2="333" y2="95" class="cnn-arrow" />
<!-- Pool 2 -->
<rect x="335" y="80" width="45" height="30" class="cnn-layer cnn-layer-pool" stroke="#10b981" />
<text x="357" y="100" class="cnn-label" text-anchor="middle" font-size="10">Pool</text>
<text x="357" y="117" class="cnn-desc" text-anchor="middle">8×8</text>
<line x1="380" y1="95" x2="408" y2="95" class="cnn-arrow" />
<!-- Flatten -->
<rect x="410" y="75" width="45" height="40" class="cnn-layer cnn-layer-fc" stroke="#8b5cf6" />
<text x="432" y="100" class="cnn-label" text-anchor="middle" font-size="10">Flatten</text>
<line x1="455" y1="95" x2="483" y2="95" class="cnn-arrow" />
<!-- FC Output -->
<rect x="485" y="70" width="50" height="50" class="cnn-layer cnn-layer-fc" stroke="#8b5cf6" />
<text x="510" y="98" class="cnn-label" text-anchor="middle" font-size="11">FC</text>
<text x="510" y="113" class="cnn-desc" text-anchor="middle">10 out</text>
<!-- Legend -->
<rect x="20" y="165" width="515" height="170" fill="#eff6ff" stroke="#3b82f6" stroke-width="1" rx="4" />
<text x="40" y="188" class="cnn-label" font-size="13" font-weight="600">Key Concepts:</text>
<line x1="40" y1="196" x2="520" y2="196" stroke="#cbd5e1" stroke-width="0.5" />
<text x="40" y="214" class="cnn-label" font-size="11">• Convolutional layers: Extract spatial features using learned filters</text>
<text x="40" y="232" class="cnn-label" font-size="11">• ReLU activation: Introduces non-linearity (max(0, x))</text>
<text x="40" y="250" class="cnn-label" font-size="11">• Pooling layers: Downsample feature maps, reduce spatial dimensions</text>
<text x="40" y="268" class="cnn-label" font-size="11">• Flatten: Converts 2D feature maps to 1D vector for FC layers</text>
<text x="40" y="286" class="cnn-label" font-size="11">• Fully Connected (FC): Combines all features for final classification</text>
<!-- Legend colour key -->
<rect x="40" y="300" width="12" height="12" fill="#dbeafe" stroke="#3b82f6" stroke-width="1" rx="2"/>
<text x="58" y="311" class="cnn-desc" font-size="10">Conv/FC</text>
<rect x="120" y="300" width="12" height="12" fill="#dcfce7" stroke="#10b981" stroke-width="1" rx="2"/>
<text x="138" y="311" class="cnn-desc" font-size="10">Pool</text>
<rect x="185" y="300" width="12" height="12" fill="#fce7f3" stroke="#8b5cf6" stroke-width="1" rx="2"/>
<text x="203" y="311" class="cnn-desc" font-size="10">FC/Flatten</text>
</svg>
<div class="diagram-caption">Figure: Figure: Convolutional Neural Network architecture with successive feature extraction</div>
</div>

**The Convolution Operation**

A convolution slides a small **filter** (also called a kernel) across an image, computing a dot product at each position. A 3×3 filter has 9 learnable weights. At each position, it multiplies the 9 filter weights by the 9 pixels underneath, sums the result, and writes that single number to the output **feature map**.

**Worked Example — 3×3 Convolution:**

Input patch (3×3 region of image):
[[1, 0, 1], [0, 1, 0], [1, 0, 1]]

Filter (edge detector):
[[1, 0, −1], [1, 0, −1], [1, 0, −1]]

Output = (1×1) + (0×0) + (1×−1) + (0×1) + (1×0) + (0×−1) + (1×1) + (0×0) + (1×−1) = 1 + 0 − 1 + 0 + 0 + 0 + 1 + 0 − 1 = **0**

This filter detects vertical edges: it responds strongly where the left side is bright and the right side is dark.

**Parameter Efficiency — Why CNNs Beat Dense Layers for Images**

A fully-connected layer on a 224×224×3 image needs 150,528 weights *per neuron*. A 3×3 convolutional filter has only 27 parameters (9 weights × 3 color channels), yet it processes the *entire* image by sliding across all positions. This is **weight sharing** — the same filter applies everywhere, which also gives CNNs **translation invariance**: a cat ear is detected the same way whether it's in the top-left or bottom-right of the image.

**Pooling — Reducing Spatial Dimensions**

After convolution, **max pooling** reduces the spatial size by taking the maximum value in each local region. A 2×2 max pool with stride 2 reduces a 16×16 feature map to 8×8, keeping the strongest activations and discarding location details.

**Key Architectural Innovations**

**Batch Normalization:** Normalizes activations within each mini-batch to have zero mean and unit variance: BN(x) = γ × (x − μ_batch) / σ_batch + β. The learnable parameters γ and β allow the network to undo the normalization if needed. This stabilizes training and allows much higher learning rates.

**Residual Connections (ResNet):** The output of a residual block is y = F(x) + x — the layer's output *plus* the original input. The network only needs to learn the *residual* (the change). If F(x) ≈ 0, the layer acts as an identity function, passing information through unchanged. This allows training networks with 100+ layers by giving gradients a direct highway back through the skip connections.

**Dropout:** During training, randomly set a fraction (typically 50%) of neurons to zero. This forces the network to not rely on any single neuron, acting as a form of ensemble regularization. At inference time, all neurons are active but outputs are scaled accordingly.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Define a CNN for CIFAR-10
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Conv block 1: 3 input channels → 32 filters
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 32x32 → 32x32
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 32x32 → 16x16

            # Conv block 2: 32 → 64 filters
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 16x16 → 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 16x16 → 8x8

            # Conv block 3: 64 → 128 filters
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # 8x8 → 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 8x8 → 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                 # 128 × 4 × 4 = 2048
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),              # dropout for regularization
            nn.Linear(256, 10),           # 10 classes
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Count parameters
model = SimpleCNN()
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")  # ~560K — much less than a dense network

# Training setup
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_data = datasets.CIFAR10('.', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training loop (abbreviated)
for epoch in range(3):
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    print(f"Epoch {epoch}: loss={total_loss/len(train_loader):.4f}, "
          f"train_acc={correct/total:.4f}")

# Convolution from scratch (understanding what PyTorch does)
import numpy as np
def conv2d_manual(image, kernel):
    """Apply a single 2D convolution filter to a single-channel image."""
    h, w = image.shape
    kh, kw = kernel.shape
    out_h, out_w = h - kh + 1, w - kw + 1
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i:i+kh, j:j+kw]
            output[i, j] = np.sum(patch * kernel)  # dot product!
    return output

# Edge detection filter
edge_filter = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)
test_image = np.random.rand(8, 8)
feature_map = conv2d_manual(test_image, edge_filter)
print(f"Input: {test_image.shape} → Feature map: {feature_map.shape}")  # (8,8) → (6,6)
```

**Math Connections (ML3–ML4):**
- ML3: Convolution as sliding dot product; pooling as spatial downsampling; parameter counting
- ML4: Weight sharing and translation invariance; batch normalization as variance stabilization; residual connections as identity + residual decomposition; dropout as approximate Bayesian inference

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| CNN Explainer — Interactive | Interactive visualization | https://poloclub.github.io/cnn-explainer |
| CNNs — 3Blue1Brown (But what is a convolution?) | Video (23 min) | https://www.youtube.com/watch?v=KuXjwB4LzSA |
| Stanford CS231n — CNNs | Full course | https://cs231n.stanford.edu |
| ResNet Paper Explained | Video (20 min) | https://www.youtube.com/watch?v=GWt6Fu05voI |
| PyTorch CNN Tutorial | Code tutorial | https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html |
| Batch Normalization — DeepLearning.AI | Video (10 min) | https://www.youtube.com/watch?v=nUUqwaxLnWs |

---

### Lesson 58: Deep Neural Network Architectures II

Before transformers conquered NLP, **Recurrent Neural Networks (RNNs)** were the dominant architecture for sequences — text, speech, time series. Understanding RNNs and their successor **LSTMs** is essential both historically (you'll encounter them in papers and codebases) and conceptually (the problems they solved and failed to solve explain *why* transformers were such a breakthrough).


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 380" xmlns="http://www.w3.org/2000/svg" class="rnn-svg" style="max-width:560px">
<defs>
  <marker id="rnn-arrowhead-blue" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#3b82f6"/>
  </marker>
  <marker id="rnn-arrowhead-amber" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#f59e0b"/>
  </marker>
</defs>
<style>
  .rnn-cell { fill: #dbeafe; stroke: #0284c7; stroke-width: 2; }
  .rnn-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #1e293b; font-weight: 500; }
  .rnn-value { font-family: 'JetBrains Mono', monospace; font-size: 11px; fill: #1e293b; }
  .rnn-arrow { stroke: #3b82f6; stroke-width: 2.5; fill: none; marker-end: url(#rnn-arrowhead-blue); }
  .rnn-recurrent { stroke: #f59e0b; stroke-width: 2.5; stroke-dasharray: 4,4; fill: none; marker-end: url(#rnn-arrowhead-amber); }
  .rnn-desc { font-family: 'Inter', sans-serif; font-size: 11px; fill: #475569; }
  @media (prefers-color-scheme: dark) {
    .rnn-label { fill: #e2e8f0;         .rnn-value { fill: #e2e8f0; }
        .rnn-desc { fill: #94a3b8; }
      }
    .rnn-value { fill: #e2e8f0; }
    .rnn-desc { fill: #cbd5e1; }
          .rnn-desc { fill: #94a3b8; }
      }
</style>
<text x="280" y="25" class="rnn-label" font-size="14" font-weight="600" text-anchor="middle">Unrolled RNN/LSTM (3 Time Steps)</text>

<!-- Time step t=0 -->
<rect x="55" y="55" width="80" height="60" rx="6" class="rnn-cell"/>
<text x="95" y="82" class="rnn-label" text-anchor="middle" font-size="11">RNN Cell</text>
<text x="95" y="98" class="rnn-value" text-anchor="middle" font-size="10">t = 0</text>
<!-- Input t=0 -->
<line x1="95" y1="180" x2="95" y2="117" class="rnn-arrow"/>
<text x="95" y="198" class="rnn-label" text-anchor="middle" font-size="11">x₀</text>
<!-- Output t=0 -->
<line x1="95" y1="55" x2="95" y2="20" class="rnn-arrow"/>
<text x="95" y="14" class="rnn-label" text-anchor="middle" font-size="11">h₀</text>

<!-- Time step t=1 -->
<rect x="215" y="55" width="80" height="60" rx="6" class="rnn-cell"/>
<text x="255" y="82" class="rnn-label" text-anchor="middle" font-size="11">RNN Cell</text>
<text x="255" y="98" class="rnn-value" text-anchor="middle" font-size="10">t = 1</text>
<!-- Input t=1 -->
<line x1="255" y1="180" x2="255" y2="117" class="rnn-arrow"/>
<text x="255" y="198" class="rnn-label" text-anchor="middle" font-size="11">x₁</text>
<!-- Output t=1 -->
<line x1="255" y1="55" x2="255" y2="20" class="rnn-arrow"/>
<text x="255" y="14" class="rnn-label" text-anchor="middle" font-size="11">h₁</text>

<!-- Time step t=2 -->
<rect x="375" y="55" width="80" height="60" rx="6" class="rnn-cell"/>
<text x="415" y="82" class="rnn-label" text-anchor="middle" font-size="11">RNN Cell</text>
<text x="415" y="98" class="rnn-value" text-anchor="middle" font-size="10">t = 2</text>
<!-- Input t=2 -->
<line x1="415" y1="180" x2="415" y2="117" class="rnn-arrow"/>
<text x="415" y="198" class="rnn-label" text-anchor="middle" font-size="11">x₂</text>
<!-- Output t=2 -->
<line x1="415" y1="55" x2="415" y2="20" class="rnn-arrow"/>
<text x="415" y="14" class="rnn-label" text-anchor="middle" font-size="11">h₂</text>

<!-- Recurrent connections -->
<line x1="135" y1="85" x2="213" y2="85" class="rnn-recurrent"/>
<line x1="295" y1="85" x2="373" y2="85" class="rnn-recurrent"/>

<!-- h_t-1 label on recurrent arrows -->
<text x="174" y="78" class="rnn-desc" text-anchor="middle" font-size="10">h₀→</text>
<text x="334" y="78" class="rnn-desc" text-anchor="middle" font-size="10">h₁→</text>

<!-- Initial hidden state -->
<line x1="20" y1="85" x2="53" y2="85" class="rnn-recurrent"/>
<text x="10" y="89" class="rnn-desc" text-anchor="middle" font-size="10">h₋₁</text>

<!-- Time labels -->
<text x="95" y="220" class="rnn-desc" text-anchor="middle">Time step 0</text>
<text x="255" y="220" class="rnn-desc" text-anchor="middle">Time step 1</text>
<text x="415" y="220" class="rnn-desc" text-anchor="middle">Time step 2</text>

<!-- Legend -->
<rect x="30" y="240" width="500" height="125" fill="#eff6ff" stroke="#3b82f6" stroke-width="1" rx="4" />
<text x="50" y="262" class="rnn-label" font-size="12" font-weight="600">RNN/LSTM Concepts:</text>
<line x1="50" y1="270" x2="520" y2="270" stroke="#cbd5e1" stroke-width="0.5" />
<text x="50" y="289" class="rnn-label" font-size="11">• Hidden state (h): Carries context information across time steps</text>
<text x="50" y="307" class="rnn-label" font-size="11">• Recurrent connections (dashed): Pass hidden state from t to t+1</text>
<text x="50" y="325" class="rnn-label" font-size="11">• LSTM adds cell state (c) and gates to control information flow</text>
<text x="50" y="343" class="rnn-label" font-size="11">• Input (x) at each step combined with previous hidden state</text>
</svg>
<div class="diagram-caption">Figure: Figure: Unrolled RNN showing hidden state passing across time steps</div>
</div>

**RNNs — Processing Sequences with Memory**

A standard feedforward network processes each input independently. An RNN maintains a **hidden state** that carries information from previous time steps:

hₜ = tanh(Wₕhₜ₋₁ + Wₓxₜ + b)

At each time step t, the RNN takes the current input xₜ and the previous hidden state hₜ₋₁, combines them through a matrix multiplication and tanh activation, and produces a new hidden state hₜ. This hidden state is the network's "memory" of everything it has seen so far.

**Worked Example — RNN Processing a 3-word Sentence:**

Suppose each word is embedded as a 2D vector, and hidden size = 2.

Input: x₁ = [1, 0], x₂ = [0, 1], x₃ = [1, 1]
Wₓ = [[0.5, 0.3], [0.2, 0.7]], Wₕ = [[0.1, 0.4], [0.6, 0.2]], b = [0, 0]
h₀ = [0, 0] (initial hidden state)

Step 1: h₁ = tanh(Wₕ[0,0] + Wₓ[1,0]) = tanh([0.5, 0.2]) = [0.462, 0.197]
Step 2: h₂ = tanh(Wₕ[0.462, 0.197] + Wₓ[0,1]) = tanh([0.125, 0.977]) = [0.124, 0.751]
Step 3: h₃ = tanh(Wₕ[0.124, 0.751] + Wₓ[1,1]) = tanh([0.813, 0.924]) = [0.671, 0.727]

The final hidden state h₃ = [0.671, 0.727] encodes the entire sequence.

**The Vanishing Gradient Problem in RNNs**

During backpropagation through time (BPTT), gradients must travel backward through every time step. The gradient for the first time step involves a product of T Jacobian matrices:

∂L/∂h₁ = (∂hₜ/∂hₜ₋₁) × (∂hₜ₋₁/∂hₜ₋₂) × … × (∂h₂/∂h₁) × ∂L/∂hₜ

If the largest eigenvalue of each Jacobian is less than 1, this product shrinks exponentially → **vanishing gradient** (early tokens are forgotten). If greater than 1, it grows exponentially → **exploding gradient**. This is why vanilla RNNs struggle with sequences longer than ~20 tokens.

**LSTMs — Gates That Control Memory**

LSTMs solve the vanishing gradient problem with a **cell state** cₜ that flows through time with minimal modification, plus three **gates** that control information flow:

- **Forget gate**: fₜ = σ(W_f[hₜ₋₁, xₜ] + b_f) — what to erase from memory (sigmoid → values in [0,1])
- **Input gate**: iₜ = σ(W_i[hₜ₋₁, xₜ] + b_i) — what new information to store
- **Output gate**: oₜ = σ(W_o[hₜ₋₁, xₜ] + b_o) — what to output from memory

Cell state update: cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ tanh(W_c[hₜ₋₁, xₜ] + b_c)

The ⊙ means element-wise multiplication. The sigmoid acts as a "dimmer switch" — each memory cell independently decides how much to forget (×0 = erase completely, ×1 = keep everything). The cell state provides a gradient highway similar to residual connections.

**Why Transformers Replaced RNNs:** RNNs process tokens sequentially — token 100 must wait for tokens 1–99 to finish. Transformers process all tokens in parallel via attention. Training a transformer on a GPU is orders of magnitude faster, and attention can directly connect any two tokens regardless of distance.

```python
import numpy as np
import torch
import torch.nn as nn

# RNN cell from scratch
def rnn_cell(x_t, h_prev, Wx, Wh, b):
    """Single RNN step: h_t = tanh(Wh @ h_prev + Wx @ x_t + b)"""
    return np.tanh(Wh @ h_prev + Wx @ x_t + b)

# Process a sequence
np.random.seed(42)
hidden_size = 4
input_size = 3
Wx = np.random.randn(hidden_size, input_size) * 0.5
Wh = np.random.randn(hidden_size, hidden_size) * 0.5
b = np.zeros(hidden_size)

sequence = [np.random.randn(input_size) for _ in range(10)]
h = np.zeros(hidden_size)

print("RNN processing sequence:")
for t, x_t in enumerate(sequence):
    h = rnn_cell(x_t, h, Wx, Wh, b)
    print(f"  t={t}: h = [{', '.join(f'{v:.3f}' for v in h)}]")

# Vanishing gradient demonstration
print("\n=== Vanishing Gradient Demo ===")
def tanh_derivative(x):
    return 1 - np.tanh(x)**2  # max is 1.0 at x=0

# Simulate gradient flow backward through time
gradient = 1.0
for t in range(20):
    # Each step multiplies by tanh derivative (~0.5 on average) and Wh
    jacobian_eigenvalue = 0.7  # typical for tanh RNN
    gradient *= jacobian_eigenvalue
    if t in [0, 4, 9, 14, 19]:
        print(f"  After {t+1} steps: gradient magnitude = {gradient:.6f}")

# LSTM in PyTorch
print("\n=== LSTM in PyTorch ===")
lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
x = torch.randn(1, 15, 10)  # batch=1, seq_len=15, features=10
output, (h_n, c_n) = lstm(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")    # [1, 15, 20] — hidden state at each step
print(f"Final hidden: {h_n.shape}")       # [2, 1, 20] — 2 layers
print(f"Final cell:   {c_n.shape}")       # [2, 1, 20]

# Sentiment classification with LSTM
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 2)  # positive/negative

    def forward(self, x):
        embedded = self.embedding(x)             # [batch, seq_len, embed_dim]
        _, (h_n, _) = self.lstm(embedded)        # h_n: [1, batch, hidden_dim]
        return self.classifier(h_n.squeeze(0))   # [batch, 2]

model = SentimentLSTM(vocab_size=10000)
params = sum(p.numel() for p in model.parameters())
print(f"\nSentiment LSTM parameters: {params:,}")
```

**Math Connections (ML3–ML4):**
- ML3: Recurrence as "current output depends on previous output"; sigmoid as a gate between 0 and 1
- ML4: Recurrence relations as dynamical systems; vanishing gradients as eigenvalue analysis of Jacobian products; LSTM cell state as a gradient highway; computational complexity O(T × d²) for RNNs vs O(T² × d) for transformers

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| RNNs Explained — StatQuest | Video (16 min) | https://www.youtube.com/watch?v=AsNTP8Kwu80 |
| LSTM Explained — StatQuest | Video (18 min) | https://www.youtube.com/watch?v=YCzL96nL7j0 |
| Understanding LSTMs — Chris Olah | Blog (classic) | https://colah.github.io/posts/2015-08-Understanding-LSTMs |
| Sequence Models — DeepLearning.AI | Course (audit free) | https://www.coursera.org/learn/nlp-sequence-models |
| RNN Effectiveness — Andrej Karpathy | Blog | https://karpathy.github.io/2015/05/21/rnn-effectiveness |
| Stanford CS224N — RNNs & LSTMs | Lecture | https://web.stanford.edu/class/cs224n |

**Weeks 19–20 Project:** Neural network from scratch:
1. Implement a 3-layer neural network in pure numpy (no PyTorch/TensorFlow)
2. Implement forward pass, cross-entropy loss, and full backpropagation
3. Train on MNIST or your domain data. Achieve >95% accuracy.
4. Then build the same network in PyTorch. Verify your gradients match (within numerical precision).
5. Write a technical report explaining every equation: what it computes, why it works, and how it connects to the math you've learned.

---

