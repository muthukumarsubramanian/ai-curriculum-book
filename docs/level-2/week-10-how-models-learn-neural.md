## Week 10: How Models Learn — Neural Networks

### Lesson 27: Neurons, Layers & Networks

A neural network is built entirely from math you already know — linear equations and simple functions. A **single neuron** does this:

output = activation(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)

That's it. Take some inputs (x₁, x₂, ...), multiply each by a weight (w₁, w₂, ...), add them up, add a bias (b), and pass through an activation function. A **layer** is a group of neurons that process the same inputs in parallel. A **network** is layers stacked together, where the output of one layer becomes the input to the next.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 320" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .nn-node { stroke-width: 2; }
      .nn-line { stroke: #94a3b8; stroke-width: 1.5; opacity: 0.6; }
      .nn-line-active { stroke: #3b82f6; stroke-width: 2.5; opacity: 0.9; }
      .nn-label { font-family: 'Inter', sans-serif; font-size: 11px; fill: #64748b; text-anchor: middle; }
      .nn-value { font-family: 'JetBrains Mono', monospace; font-size: 10px; fill: #0f172a; text-anchor: middle; }
      .nn-weight { font-family: 'JetBrains Mono', monospace; font-size: 9px; fill: #3b82f6; }
      .nn-layer-label { font-family: 'Inter', sans-serif; font-size: 13px; fill: #334155; font-weight: 600; text-anchor: middle; }
      @media (prefers-color-scheme: dark) {
        .nn-label { fill: #94a3b8;         .nn-value { fill: #e2e8f0; }
        .nn-layer-label { fill: #cbd5e1; }
      }
        .nn-value { fill: #e2e8f0; }
        .nn-weight { fill: #60a5fa; }
        .nn-layer-label { fill: #cbd5e1; }
        .nn-line { stroke: #475569; }
              .nn-layer-label { fill: #cbd5e1; }
      }
    </style>
  </defs>
  <!-- Layer labels -->
  <text x="100" y="25" class="nn-layer-label">Input</text>
  <text x="300" y="25" class="nn-layer-label">Hidden</text>
  <text x="500" y="25" class="nn-layer-label">Output</text>
  <!-- Connections: Input → Hidden -->
  <line x1="130" y1="110" x2="270" y2="100" class="nn-line-active"/>
  <line x1="130" y1="110" x2="270" y2="210" class="nn-line"/>
  <line x1="130" y1="210" x2="270" y2="100" class="nn-line-active"/>
  <line x1="130" y1="210" x2="270" y2="210" class="nn-line"/>
  <!-- Connections: Hidden → Output -->
  <line x1="330" y1="100" x2="470" y2="155" class="nn-line-active"/>
  <line x1="330" y1="210" x2="470" y2="155" class="nn-line" stroke-dasharray="5,3"/>
  <!-- Weight labels -->
  <text x="185" y="95" class="nn-weight">w=0.3</text>
  <text x="185" y="128" class="nn-weight">w=0.7</text>
  <text x="185" y="193" class="nn-weight">w=-0.5</text>
  <text x="185" y="225" class="nn-weight">w=0.4</text>
  <text x="385" y="118" class="nn-weight">w=0.6</text>
  <text x="385" y="198" class="nn-weight">w=0.8</text>
  <!-- Input nodes -->
  <circle cx="100" cy="110" r="28" fill="#eff6ff" stroke="#3b82f6" class="nn-node"/>
  <text x="100" y="106" class="nn-label">x&#8321;</text>
  <text x="100" y="120" class="nn-value">1.0</text>
  <circle cx="100" cy="210" r="28" fill="#eff6ff" stroke="#3b82f6" class="nn-node"/>
  <text x="100" y="206" class="nn-label">x&#8322;</text>
  <text x="100" y="220" class="nn-value">0.5</text>
  <!-- Hidden nodes -->
  <circle cx="300" cy="100" r="28" fill="#f0fdf4" stroke="#10b981" class="nn-node"/>
  <text x="300" y="93" class="nn-label">h&#8321;</text>
  <text x="300" y="107" class="nn-value">0.75</text>
  <text x="300" y="120" style="font-size:8px;fill:#10b981;text-anchor:middle;font-family:monospace">ReLU</text>
  <circle cx="300" cy="210" r="28" fill="#fef2f2" stroke="#ef4444" class="nn-node"/>
  <text x="300" y="203" class="nn-label">h&#8322;</text>
  <text x="300" y="217" class="nn-value">0.0</text>
  <text x="300" y="230" style="font-size:8px;fill:#ef4444;text-anchor:middle;font-family:monospace">dead</text>
  <!-- Output node -->
  <circle cx="500" cy="155" r="32" fill="#fef3c7" stroke="#f59e0b" class="nn-node" stroke-width="2.5"/>
  <text x="500" y="148" class="nn-label">output</text>
  <text x="500" y="164" class="nn-value">0.537</text>
  <text x="500" y="178" style="font-size:8px;fill:#d97706;text-anchor:middle;font-family:monospace">sigmoid</text>
  <!-- Bias labels -->
  <text x="300" y="62" class="nn-weight" text-anchor="middle">b=0.1</text>
  <path d="M300,64 L300,72" stroke="#94a3b8" stroke-width="1" marker-end="none"/>
  <text x="300" y="260" class="nn-weight" text-anchor="middle">b=0.2</text>
  <text x="500" y="210" class="nn-weight" text-anchor="middle">b=-0.3</text>
  <!-- Legend -->
  <line x1="40" y1="295" x2="70" y2="295" class="nn-line-active"/>
  <text x="78" y="299" style="font-size:10px;fill:#64748b;font-family:Inter,sans-serif">Active signal</text>
  <line x1="180" y1="295" x2="210" y2="295" stroke-dasharray="5,3" class="nn-line"/>
  <text x="218" y="299" style="font-size:10px;fill:#64748b;font-family:Inter,sans-serif">Zero signal (ReLU killed)</text>
</svg>
<div class="diagram-caption">Figure: Figure: Forward pass through a 2-input, 2-hidden, 1-output neural network (values from worked example)</div>
</div>

**The architecture:**
- **Input layer**: receives the raw data (e.g., pixel values of an image)
- **Hidden layers**: process and transform the data (learn increasingly abstract features)
- **Output layer**: produces the final prediction (e.g., "cat" probability)

**Why does depth matter?** Each layer learns to detect increasingly complex patterns. In an image classifier: Layer 1 detects edges. Layer 2 combines edges into shapes (eyes, ears). Layer 3 combines shapes into objects (cat face). No single neuron can do this — it's the composition that creates power.

**Math Connection (ML2 — Algebra & Functions):**

**A neuron IS a linear equation:** w₁x₁ + w₂x₂ + b = y. You've graphed these — it's a line in 2D, a plane in 3D, or a hyperplane in higher dimensions.

**Activation functions** add nonlinearity — without them, stacking layers is pointless because a linear function of a linear function is still linear. The most common activation functions:

- **ReLU** (Rectified Linear Unit): f(x) = max(0, x). If the sum is negative, output 0. If positive, pass it through unchanged. This is a piecewise function you graphed in algebra.
- **Sigmoid**: f(x) = 1 / (1 + e^(-x)). Squashes any number to the range (0, 1). Perfect for probabilities.
- **Tanh**: f(x) = (e^x - e^(-x)) / (e^x + e^(-x)). Squashes to (-1, 1). Centered at zero.

*Worked example — tracing through a tiny network:*

2 inputs (x₁=1.0, x₂=0.5), 1 hidden layer with 2 neurons, 1 output neuron.

Hidden neuron 1: h₁ = ReLU(0.3×1.0 + 0.7×0.5 + 0.1) = ReLU(0.3 + 0.35 + 0.1) = ReLU(0.75) = 0.75
Hidden neuron 2: h₂ = ReLU(-0.5×1.0 + 0.4×0.5 + 0.2) = ReLU(-0.5 + 0.2 + 0.2) = ReLU(-0.1) = 0.0

Output: o = sigmoid(0.6×0.75 + 0.8×0.0 + (-0.3)) = sigmoid(0.45 + 0 - 0.3) = sigmoid(0.15) = 1/(1+e^(-0.15)) ≈ 0.537

The network predicts 53.7% probability. Notice how h₂ = 0 because ReLU killed the negative value — that neuron is "off" for this input. This is how networks learn to be selective.

**Math Connection (ML3 — Advanced):**

A layer of n neurons processing m inputs is a **matrix multiplication**:

output = activation(W × x + b)

Where W is an n×m weight matrix, x is an m×1 input vector, and b is an n×1 bias vector. One matrix multiply computes all neurons in a layer simultaneously. This is why GPUs (designed for fast matrix math for graphics) are essential for AI.

```python
import numpy as np

# A neural network from basic math
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Network: 2 inputs → 2 hidden neurons → 1 output
# Weights (normally learned, here we set them manually)
W_hidden = np.array([[0.3, 0.7],    # weights for hidden neuron 1
                      [-0.5, 0.4]])   # weights for hidden neuron 2
b_hidden = np.array([0.1, 0.2])

W_output = np.array([[0.6, 0.8]])    # weights for output neuron
b_output = np.array([-0.3])

# Input
x = np.array([1.0, 0.5])

# Forward pass — trace the data through the network
print("=== Forward Pass ===")
print(f"Input: {x}")

# Hidden layer
z_hidden = W_hidden @ x + b_hidden   # Matrix multiply + bias
h = relu(z_hidden)                    # Apply activation
print(f"Hidden (before activation): {z_hidden}")
print(f"Hidden (after ReLU):        {h}")

# Output layer
z_output = W_output @ h + b_output
output = sigmoid(z_output)
print(f"Output (before activation): {z_output}")
print(f"Output (sigmoid):           {output[0]:.4f}")
print(f"Prediction: {output[0]:.1%} probability")

# Count parameters: this tiny network has
# W_hidden: 2×2=4 weights + 2 biases = 6
# W_output: 1×2=2 weights + 1 bias = 3
# Total: 9 parameters
# GPT-4 has ~1.8 TRILLION parameters — same math, just way more of it!
print(f"\nTotal parameters: {W_hidden.size + b_hidden.size + W_output.size + b_output.size}")
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Neural Networks — 3Blue1Brown (Chapter 1) | Video (19 min) | https://www.youtube.com/watch?v=aircAruvnKk |
| Gradient Descent — 3Blue1Brown (Chapter 2) | Video (21 min) | https://www.youtube.com/watch?v=IHZwWFHWa-w |
| Tensorflow Playground | Interactive | https://playground.tensorflow.org |
| Neural Network Explained — StatQuest | Video (20 min) | https://www.youtube.com/watch?v=CqOfi41LfDw |
| ReLU Activation — StatQuest | Video (8 min) | https://www.youtube.com/watch?v=68BZ5f7P94Q |
| Matrix Multiplication — Khan Academy | Interactive | https://www.khanacademy.org/math/precalculus/x9e81a4f98389efdf:matrices/x9e81a4f98389efdf:multiplying-matrices-by-matrices/v/matrix-multiplication-intro |
| MIT Intro to Deep Learning (Lecture 1) | Video (60 min) | https://introtodeeplearning.mit.edu |

---

### Lesson 28: The Training Loop — How Networks Learn

Every neural network learns through the same four-step process, repeated thousands or millions of times:


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 500" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .tl-box { stroke-width: 2; }
      .tl-arrow { stroke-width: 2.5; fill: none; marker-end: url(#arrowhead); }
      .tl-label { font-family: 'Inter', sans-serif; font-size: 13px; fill: #ffffff; text-anchor: middle; font-weight: 600; }
      .tl-stage { font-family: 'Inter', sans-serif; font-size: 11px; fill: #ffffff; text-anchor: middle; }
      .tl-title { font-family: 'Inter', sans-serif; font-size: 14px; fill: #334155; font-weight: 600; text-anchor: middle; }
      .tl-note { font-family: 'Inter', sans-serif; font-size: 12px; fill: #64748b; text-anchor: center; font-style: italic; }
      @media (prefers-color-scheme: dark) {
        .tl-title { fill: #cbd5e1; }
        .tl-note { fill: #94a3b8; }
      }
    </style>
    <marker id="arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#64748b"/>
    </marker>
  </defs>
  <!-- Title -->
  <text x="300" y="30" class="tl-title">The Training Loop: Iterative Process</text>

  <!-- Stage 1: Forward Pass (Blue) -->
  <rect x="80" y="100" width="140" height="100" rx="10" fill="#3b82f6" class="tl-box" stroke="#3b82f6"/>
  <text x="150" y="135" class="tl-label">Forward Pass</text>
  <text x="150" y="155" class="tl-stage">Input → Prediction</text>

  <!-- Arrow 1: Forward to Loss -->
  <path d="M 220 150 L 280 150" class="tl-arrow" stroke="#64748b"/>

  <!-- Stage 2: Loss (Red) -->
  <rect x="280" y="100" width="140" height="100" rx="10" fill="#ef4444" class="tl-box" stroke="#ef4444"/>
  <text x="350" y="135" class="tl-label">Loss</text>
  <text x="350" y="155" class="tl-stage">Compare vs Target</text>

  <!-- Arrow 2: Loss to Backward (down-right) -->
  <path d="M 350 200 Q 380 250 350 280" class="tl-arrow" stroke="#64748b"/>

  <!-- Stage 3: Backward Pass (Purple) -->
  <rect x="280" y="280" width="140" height="100" rx="10" fill="#8b5cf6" class="tl-box" stroke="#8b5cf6"/>
  <text x="350" y="315" class="tl-label">Backward Pass</text>
  <text x="350" y="335" class="tl-stage">Compute Gradients</text>

  <!-- Arrow 3: Backward to Update (down-left) -->
  <path d="M 280 330 Q 220 330 150 330" class="tl-arrow" stroke="#64748b"/>

  <!-- Stage 4: Update Weights (Green) -->
  <rect x="80" y="280" width="140" height="100" rx="10" fill="#10b981" class="tl-box" stroke="#10b981"/>
  <text x="150" y="315" class="tl-label">Update Weights</text>
  <text x="150" y="335" class="tl-stage">Adjust Parameters</text>

  <!-- Cycle arrow going up-right back to start -->
  <path d="M 80 330 Q 40 240 80 150" class="tl-arrow" stroke="#f59e0b" stroke-dasharray="5,5"/>

  <!-- Note -->
  <text x="300" y="460" class="tl-note">Repeat until loss is small enough</text>
</svg>
<div class="diagram-caption">Figure: Figure: Training loop cycles through forward pass, loss calculation, backpropagation, and weight updates</div>
</div>

**1. Forward pass:** Data flows through the network, layer by layer, producing a prediction.
**2. Loss calculation:** A **loss function** measures how wrong the prediction was — a single number representing "how bad did we do?"
**3. Backward pass (backpropagation):** The error signal flows backward through the network, computing how much each weight contributed to the mistake.
**4. Weight update:** Each weight is nudged slightly in the direction that would reduce the error.

This cycle — predict, measure error, trace blame, adjust — is how all neural networks learn. It's analogous to how you learn from mistakes: try something, see what went wrong, figure out what caused the error, and adjust your approach.

**Loss Functions — Measuring "How Wrong"**

The loss function is the heart of training. Common choices:

- **Mean Squared Error (MSE)**: for regression (predicting numbers). MSE = (1/n) × Σ(predictedᵢ - actualᵢ)². You already know this from standard deviation — same idea of measuring squared distances.
- **Cross-Entropy Loss**: for classification. Penalizes confident wrong answers severely. If the model says "99% cat" but it's a dog, the loss is huge. If it says "51% cat" but it's a dog, the loss is moderate.

**Math Connection (ML2 — Algebra & Functions):**

**Learning rate (α)** is the most important hyperparameter. It controls how big a step you take when adjusting weights:

new_weight = old_weight - α × gradient

Imagine you're blindfolded, trying to find the lowest point in a valley:
- **α too large** (big steps): you overshoot the bottom, bouncing back and forth, maybe going uphill
- **α too small** (tiny steps): you creep along and might never reach the bottom in reasonable time
- **α just right**: steady descent to the minimum

*Worked example — gradient descent in 1D:*

Suppose loss = (w - 3)². The minimum is at w = 3. The gradient (slope) = 2(w - 3).

Starting at w = 10, with learning rate α = 0.1:
- Step 1: gradient = 2(10-3) = 14. w = 10 - 0.1×14 = 8.6
- Step 2: gradient = 2(8.6-3) = 11.2. w = 8.6 - 0.1×11.2 = 7.48
- Step 3: gradient = 2(7.48-3) = 8.96. w = 7.48 - 0.1×8.96 = 6.58
- ... after 20 steps, w ≈ 3.01 (very close to the minimum!)

**Math Connection (ML3 — Advanced):**

**Gradient = slope in multiple dimensions.** With 1000 weights, the gradient is a vector of 1000 partial derivatives, each telling you how much the loss changes when you adjust one specific weight:

∇Loss = [∂Loss/∂w₁, ∂Loss/∂w₂, ..., ∂Loss/∂w₁₀₀₀]

The gradient points in the direction of steepest **ascent**. We go in the **opposite** direction (negative gradient) to descend — hence "gradient descent."

**Epochs, batches, and iterations:** An **epoch** = one complete pass through all training data. A **batch** = a subset of training data (e.g., 32 samples). Why use batches instead of the full dataset? Computing gradients on all data at once is slow and memory-intensive. Batches give approximate but much faster gradient updates — the noise actually helps avoid getting stuck in bad local minima.

```python
import numpy as np

# Gradient descent from scratch — see every step
def mse_loss(predictions, targets):
    return np.mean((predictions - targets) ** 2)

# Simple problem: learn y = 2x + 1
np.random.seed(42)
X = np.random.uniform(0, 10, 50)
y_true = 2 * X + 1 + np.random.normal(0, 0.5, 50)  # True line + noise

# Initialize random weights
w = np.random.randn()  # slope
b = np.random.randn()  # intercept
learning_rate = 0.001

print(f"Initial: w={w:.3f}, b={b:.3f} (target: w=2.0, b=1.0)")
print(f"Initial loss: {mse_loss(w * X + b, y_true):.2f}")

# Training loop
for epoch in range(100):
    # Forward pass
    predictions = w * X + b
    
    # Compute loss
    loss = mse_loss(predictions, y_true)
    
    # Backward pass (compute gradients)
    errors = predictions - y_true           # prediction errors
    grad_w = 2 * np.mean(errors * X)       # ∂Loss/∂w
    grad_b = 2 * np.mean(errors)           # ∂Loss/∂b
    
    # Update weights (gradient descent step)
    w = w - learning_rate * grad_w
    b = b - learning_rate * grad_b
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}: loss={loss:.4f}, w={w:.3f}, b={b:.3f}")

print(f"\nFinal: w={w:.3f}, b={b:.3f}")
print(f"Target: w=2.000, b=1.000")
print(f"Final loss: {mse_loss(w * X + b, y_true):.4f}")
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Backpropagation — 3Blue1Brown (Chapter 3) | Video (14 min) | https://www.youtube.com/watch?v=Ilg3gGewQ5U |
| Gradient Descent — StatQuest | Video (10 min) | https://www.youtube.com/watch?v=sDv4f4s2SB8 |
| Loss Functions — StatQuest | Video (12 min) | https://www.youtube.com/watch?v=Skc8KaX1dqM |
| Google ML Crash Course — Training | Free course | https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent |
| Learning Rate Explained — Jeremy Jordan | Blog post | https://www.jeremyjordan.me/nn-learning-rate |
| Andrej Karpathy — Micrograd | Video (2.5 hrs) | https://www.youtube.com/watch?v=VMj-3S1tku0 |

---

### Lesson 29: Overfitting & Generalization

Overfitting is the **#1 problem** in machine learning. A model that memorizes its training data instead of learning general patterns will fail on new data — like memorizing specific test answers but not being able to solve variations of the same problems.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 450" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .oc-axis { stroke: #94a3b8; stroke-width: 2; }
      .oc-grid { stroke: #e2e8f0; stroke-width: 1; }
      .oc-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #64748b; text-anchor: middle; }
      .oc-title { font-family: 'Inter', sans-serif; font-size: 14px; fill: #334155; font-weight: 600; }
      .oc-train { stroke: #3b82f6; stroke-width: 2.5; fill: none; }
      .oc-val { stroke: #ef4444; stroke-width: 2.5; fill: none; stroke-dasharray: 5,5; }
      .oc-mark { fill: #10b981; }
      .oc-zone { fill: #fef3c7; opacity: 0.3; }
      .oc-text { font-family: 'Inter', sans-serif; font-size: 11px; fill: #0f172a; font-weight: 600; }
      @media (prefers-color-scheme: dark) {
        .oc-axis { stroke: #475569;         .oc-title { fill: #cbd5e1; }
        .oc-text { fill: #e2e8f0; }
      }
        .oc-grid { stroke: #334155; }
        .oc-label { fill: #94a3b8; }
        .oc-title { fill: #cbd5e1; }
        .oc-text { fill: #e2e8f0; }
              .oc-text { fill: #e2e8f0; }
      }
    </style>
  </defs>
  <!-- Title -->
  <text x="300" y="25" class="oc-title">Overfitting: Training vs Validation Loss</text>

  <!-- Grid lines -->
  <line x1="80" y1="80" x2="80" y2="340" class="oc-grid"/>
  <line x1="150" y1="80" x2="150" y2="340" class="oc-grid"/>
  <line x1="220" y1="80" x2="220" y2="340" class="oc-grid"/>
  <line x1="290" y1="80" x2="290" y2="340" class="oc-grid"/>
  <line x1="360" y1="80" x2="360" y2="340" class="oc-grid"/>
  <line x1="430" y1="80" x2="430" y2="340" class="oc-grid"/>
  <line x1="500" y1="80" x2="500" y2="340" class="oc-grid"/>

  <!-- Axes -->
  <line x1="60" y1="350" x2="550" y2="350" class="oc-axis"/>
  <line x1="60" y1="50" x2="60" y2="350" class="oc-axis"/>

  <!-- Axis labels -->
  <text x="570" y="355" class="oc-label">Training Epochs</text>
  <text x="25" y="30" class="oc-label">Loss</text>

  <!-- Epoch markers -->
  <text x="80" y="370" class="oc-label">0</text>
  <text x="150" y="370" class="oc-label">20</text>
  <text x="220" y="370" class="oc-label">40</text>
  <text x="290" y="370" class="oc-label">60</text>
  <text x="360" y="370" class="oc-label">80</text>
  <text x="430" y="370" class="oc-label">100</text>

  <!-- Training loss curve (solid, steadily decreasing) -->
  <path d="M 80 320 Q 150 280 220 240 Q 290 200 360 170 Q 430 160 500 155" class="oc-train"/>

  <!-- Validation loss curve (dashed, decreases then increases) -->
  <path d="M 80 310 Q 150 260 220 210 Q 290 180 360 175 Q 430 200 500 280" class="oc-val"/>

  <!-- Best model marker (minimum validation loss) -->
  <circle cx="360" cy="175" r="6" class="oc-mark"/>
  <text x="360" y="160" class="oc-label" style="font-size:11px;font-weight:600;fill:#10b981">Best model</text>

  <!-- Overfitting zone -->
  <rect x="380" y="50" width="120" height="300" class="oc-zone"/>
  <text x="440" y="210" class="oc-text">Overfitting</text>
  <text x="440" y="225" class="oc-text">zone</text>

  <!-- Legend -->
  <line x1="80" y1="400" x2="120" y2="400" class="oc-train"/>
  <text x="135" y="405" class="oc-label" style="text-anchor:start">Training loss</text>

  <line x1="280" y1="400" x2="320" y2="400" class="oc-val"/>
  <text x="335" y="405" class="oc-label" style="text-anchor:start">Validation loss</text>
</svg>
<div class="diagram-caption">Figure: Figure: Training loss decreases steadily while validation loss increases after the optimal point, indicating overfitting</div>
</div>

**How to detect overfitting:** Track two metrics during training:
- **Training loss**: how well the model fits the data it's learning from
- **Validation loss**: how well the model performs on data it has **never seen**

When training loss keeps dropping but validation loss starts rising, you're overfitting. The model is memorizing noise in the training data rather than learning the underlying pattern.

**The Four Main Cures:**

**Dropout:** During each training step, randomly "turn off" a fraction of neurons (typically 20-50%). This forces the network to not rely on any single neuron — like studying with different groups of friends so you don't become dependent on one person's notes.

**Weight decay (L2 regularization):** Add a penalty to the loss for large weights: Loss_total = Loss_original + λ × Σ(wᵢ²). This encourages the model to keep weights small, which produces smoother, simpler functions.

**Data augmentation:** Create variations of training data. For images: flip, rotate, crop, adjust brightness. For text: synonym replacement, back-translation. More diverse training data makes overfitting harder.

**Early stopping:** Monitor validation loss and stop training when it starts increasing for several consecutive epochs, even if training loss is still decreasing.

**Math Connection (ML2 — Algebra & Functions):**

*Worked example — polynomial overfitting:*

Fit polynomials of increasing degree to 8 data points:

- **Degree 1** (line): y = 2.1x + 3. Doesn't capture curvature. Underfits.
- **Degree 2** (parabola): y = -0.3x² + 4x + 1. Captures the general trend. Just right.
- **Degree 7** (passes through every point): The curve hits every training point perfectly (training error = 0!) but oscillates wildly between points. On new data, it predicts nonsensical values.

A degree-n polynomial has n+1 coefficients (parameters). More parameters = more flexibility = more risk of overfitting. A neural network with millions of parameters has extreme flexibility — regularization is essential.

**Math Connection (ML3 — Advanced):**

**L1 and L2 regularization** modify the loss function:

- **L2 (Ridge):** Loss = MSE + λ × Σ(wᵢ²). Penalizes large weights quadratically. Weights shrink toward zero but rarely reach it. Produces smooth models.
- **L1 (Lasso):** Loss = MSE + λ × Σ|wᵢ|. Penalizes weights linearly. Pushes some weights to **exactly zero**, effectively removing those features. This is automatic feature selection!
- **λ (lambda)** is a hyperparameter you choose: bigger λ = more regularization = simpler model. Too much regularization → underfitting.

**Cross-validation** gives a more reliable estimate of model performance. Instead of one train/test split (which might be lucky or unlucky), split data into k folds (typically k=5). Train k times, each time holding out a different fold for validation. Average the k results.

```python
import numpy as np

# Demonstrating overfitting with polynomial regression
np.random.seed(42)

# True function: y = 0.5x² - 2x + 3 (a simple parabola)
X = np.sort(np.random.uniform(0, 6, 10))
y_true = 0.5 * X**2 - 2*X + 3 + np.random.normal(0, 0.5, 10)

# Fit polynomials of different degrees
test_X = np.linspace(0, 6, 100)

for degree in [1, 2, 8]:
    coeffs = np.polyfit(X, y_true, degree)
    poly = np.poly1d(coeffs)
    
    train_predictions = poly(X)
    train_mse = np.mean((y_true - train_predictions)**2)
    
    # Simulate test data (same function, different noise)
    test_y = 0.5 * test_X**2 - 2*test_X + 3 + np.random.normal(0, 0.5, 100)
    test_predictions = poly(test_X)
    test_mse = np.mean((test_y - test_predictions)**2)
    
    print(f"Degree {degree:2d}: Train MSE = {train_mse:.3f}, Test MSE = {test_mse:.3f} "
          f"{'← overfit!' if test_mse > 2 * train_mse else '← good' if degree <= 2 else ''}")

# L2 Regularization (Ridge regression) from scratch
print("\n=== L2 Regularization Effect ===")
from numpy.linalg import inv

# Design matrix for degree-5 polynomial
n = len(X)
Phi = np.column_stack([X**i for i in range(6)])  # degree 5

for lam in [0, 0.01, 1.0, 100]:
    # Ridge regression: w = (Φ^T Φ + λI)^{-1} Φ^T y
    I = np.eye(6)
    w = inv(Phi.T @ Phi + lam * I) @ Phi.T @ y_true
    
    train_pred = Phi @ w
    train_mse = np.mean((y_true - train_pred)**2)
    
    # Count "effectively zero" weights
    near_zero = np.sum(np.abs(w) < 0.01)
    print(f"  λ={lam:6.2f}: Train MSE={train_mse:.3f}, Near-zero weights: {near_zero}/6")
# Higher λ → simpler model (more weights pushed toward zero)
```

**Week 10 Project:** Train a simple neural network (using Keras/TensorFlow or PyTorch) on your domain dataset.
1. Plot train vs. validation loss curves
2. Demonstrate overfitting, then fix it using at least 2 techniques
3. Write a 1-page "training diagnosis" — what happened and why
4. Compare your neural network's performance to your Week 7 k-NN/regression model. Which won? Why?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Overfitting — StatQuest | Video (8 min) | https://www.youtube.com/watch?v=Q81RR3Y5iRs |
| Regularization — StatQuest (Ridge/Lasso) | Video (21 min) | https://www.youtube.com/watch?v=Q81RR3Y5iRs |
| Cross Validation — StatQuest | Video (6 min) | https://www.youtube.com/watch?v=fSytzGwwBVw |
| Overfitting & Underfitting — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/intro-to-machine-learning |
| Dropout Explained — deeplizard | Video (8 min) | https://www.youtube.com/watch?v=ARq74QuavAo |
| Polynomial Regression — Desmos | Interactive | https://www.desmos.com/calculator |

---

