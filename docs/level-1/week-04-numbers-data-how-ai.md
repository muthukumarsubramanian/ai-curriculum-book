## Week 4: Numbers, Data & How AI Thinks

### Lesson 10: Everything is Numbers

This is the single most important idea in AI: **computers represent everything — images, text, sound, video — as numbers.** All of AI is mathematical operations on these numbers.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 700 320" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .itn-pixel { stroke: #94a3b8; stroke-width: 1; }
      .itn-label { font-family: 'Inter', sans-serif; font-size: 13px; fill: #0f172a; text-anchor: middle; font-weight: 600; }
      .itn-value { font-family: 'JetBrains Mono', monospace; font-size: 10px; fill: #0f172a; text-anchor: middle; }
      .itn-matrix { font-family: 'JetBrains Mono', monospace; font-size: 11px; fill: #0f172a; text-anchor: middle; }
      .itn-arrow { stroke: #3b82f6; stroke-width: 3; fill: none; marker-end: url(#arrowhead3); }
      @media (prefers-color-scheme: dark) {
        .itn-pixel { stroke: #475569;         .itn-label { fill: #e2e8f0; }
        .itn-value { fill: #e2e8f0; }
        .itn-matrix { fill: #e2e8f0; }
      }
        .itn-label { fill: #e2e8f0; }
        .itn-value { fill: #e2e8f0; }
        .itn-matrix { fill: #e2e8f0; }
        .itn-arrow { stroke: #60a5fa; }
              .itn-value { fill: #e2e8f0; }
        .itn-matrix { fill: #e2e8f0; }
      }
    </style>
    <marker id="arrowhead3" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#3b82f6"/>
    </marker>
  </defs>

  <!-- Left side: What you see - Smiley face grid -->
  <text x="90" y="25" class="itn-label">What You See</text>

  <!-- 4x4 pixel grid representing a smiley face -->
  <rect x="30" y="45" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="60" y="45" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="90" y="45" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="120" y="45" width="30" height="30" class="itn-pixel" fill="#ffffff"/>

  <rect x="30" y="75" width="30" height="30" class="itn-pixel" fill="#d4d4d8"/>
  <rect x="60" y="75" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="90" y="75" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="120" y="75" width="30" height="30" class="itn-pixel" fill="#d4d4d8"/>

  <rect x="30" y="105" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="60" y="105" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="90" y="105" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="120" y="105" width="30" height="30" class="itn-pixel" fill="#ffffff"/>

  <rect x="30" y="135" width="30" height="30" class="itn-pixel" fill="#808080"/>
  <rect x="60" y="135" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="90" y="135" width="30" height="30" class="itn-pixel" fill="#ffffff"/>
  <rect x="120" y="135" width="30" height="30" class="itn-pixel" fill="#808080"/>

  <!-- Arrow -->
  <path d="M 180 90 L 230 90" class="itn-arrow"/>
  <text x="205" y="75" class="itn-label" font-size="14">→</text>

  <!-- Right side: What AI sees - Matrix of numbers -->
  <text x="420" y="25" class="itn-label">What AI Sees</text>

  <!-- Matrix representation -->
  <text x="350" y="65" class="itn-matrix">[</text>
  <text x="380" y="65" class="itn-value">255</text>
  <text x="420" y="65" class="itn-value">255</text>
  <text x="460" y="65" class="itn-value">255</text>
  <text x="500" y="65" class="itn-value">255</text>
  <text x="530" y="65" class="itn-matrix">]</text>

  <text x="350" y="95" class="itn-matrix">[</text>
  <text x="380" y="95" class="itn-value">200</text>
  <text x="420" y="95" class="itn-value">255</text>
  <text x="460" y="95" class="itn-value">255</text>
  <text x="500" y="95" class="itn-value">200</text>
  <text x="530" y="95" class="itn-matrix">]</text>

  <text x="350" y="125" class="itn-matrix">[</text>
  <text x="380" y="125" class="itn-value">255</text>
  <text x="420" y="125" class="itn-value">255</text>
  <text x="460" y="125" class="itn-value">255</text>
  <text x="500" y="125" class="itn-value">255</text>
  <text x="530" y="125" class="itn-matrix">]</text>

  <text x="350" y="155" class="itn-matrix">[</text>
  <text x="380" y="155" class="itn-value">128</text>
  <text x="420" y="155" class="itn-value">255</text>
  <text x="460" y="155" class="itn-value">255</text>
  <text x="500" y="155" class="itn-value">128</text>
  <text x="530" y="155" class="itn-matrix">]</text>

  <!-- Explanation -->
  <text x="300" y="210" class="itn-label" font-size="12">Grayscale values (0-255 range):</text>
  <text x="300" y="235" class="itn-value" font-size="11">0 = black, 255 = white, 128 = gray</text>
  <text x="300" y="260" class="itn-value" font-size="11">Each pixel becomes one number</text>
  <text x="300" y="285" class="itn-value" font-size="11">Your brain reads an image, AI reads numbers</text>
</svg>
<div class="diagram-caption">Figure: Figure: Converting images to numerical data that AI can process</div>
</div>

**Images = grids of numbers:**

A grayscale image is a 2D grid where each cell contains a brightness value from 0 (black) to 255 (white). A color image has 3 grids stacked: one for Red, one for Green, one for Blue (RGB).

```python
import numpy as np

# A tiny 4x4 grayscale "image"
# 0 = black, 255 = white
image = np.array([
    [  0,  85, 170, 255],
    [  0,  85, 170, 255],
    [  0,  85, 170, 255],
    [  0,  85, 170, 255]
])
print("A 4x4 gradient image:")
print(image)
print(f"\nShape: {image.shape}")  # (4, 4) = 4 rows × 4 columns

# Brightness adjustment = multiply by a constant!
brighter = np.clip(image * 1.5, 0, 255).astype(int)
print(f"\n1.5× brighter:")
print(brighter)

# Invert colors = subtract from 255
inverted = 255 - image
print(f"\nInverted:")
print(inverted)
```

**Text = lists of numbers:**

Before an AI model processes text, it converts each word (or word-piece) into a **token ID** — just a number:

```python
# Simplified tokenization
vocabulary = {"the": 1, "cat": 2, "sat": 3, "on": 4, "mat": 5}

sentence = "the cat sat on the mat"
tokens = [vocabulary[word] for word in sentence.split()]
print(f"Sentence: '{sentence}'")
print(f"Tokens:   {tokens}")  # → [1, 2, 3, 4, 1, 5]
```

**Sound = sequences of numbers:**

Audio is sampled 44,100 times per second. Each sample is a number representing the air pressure at that instant.

**Math Connection (ML1 — Foundational):**

*Worked example — how big is an image?*
- A Full HD photo: 1920 × 1080 pixels = 2,073,600 pixels
- With 3 color channels (RGB): 2,073,600 × 3 = 6,220,800 numbers
- A 1-minute video at 30fps: 1,800 frames × 6,220,800 = **11.2 billion numbers!**

```python
# Scale of data in different media
width, height = 1920, 1080
channels = 3  # RGB
fps = 30
duration = 60  # seconds

pixels = width * height
numbers_per_frame = pixels * channels
frames = fps * duration
total_numbers = numbers_per_frame * frames

print(f"Pixels per frame: {pixels:,}")
print(f"Numbers per frame (RGB): {numbers_per_frame:,}")
print(f"Frames in 1 minute: {frames:,}")
print(f"Total numbers: {total_numbers:,}")
print(f"That's {total_numbers / 1e9:.1f} billion numbers!")
```

**Math Connection (ML2 — Algebra & Functions):**

An image is a **matrix** — a 2D array of numbers. Image processing operations are **matrix operations**:
- Brightness: multiply every element by a scalar
- Contrast: scale values away from the mean
- Blur: replace each pixel with the average of its neighbors

These are the same matrix operations you'll encounter in linear algebra, applied to real data.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| How Computers Represent Images — Computerphile | Video (10 min) | https://www.youtube.com/watch?v=EXZWHumclx0 |
| Image Kernels Explained Visually | Interactive | https://setosa.io/ev/image-kernels |
| Pixilart — Online Pixel Art Tool | Free tool | https://www.pixilart.com |
| Intro to Matrices — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/precalculus/x9e81a4f98389efdf:matrices |
| RGB Color Model — Interactive | Interactive demo | https://www.w3schools.com/colors/colors_rgb.asp |

---

### Lesson 11: Data — The Fuel of AI

A model is only as good as its training data. "Garbage in, garbage out" is the fundamental law of AI. Understanding data quality is just as important as understanding algorithms.

**Why data matters more than algorithms:**

In a famous experiment, researchers found that a simple algorithm trained on a lot of good data outperformed a sophisticated algorithm trained on less data. Data is the bottleneck, not cleverness.

**What makes data good?**
- **Volume**: enough examples to learn from (usually thousands minimum)
- **Variety**: represents the full range of real-world situations
- **Quality**: correctly labeled, no errors
- **Balance**: roughly equal representation of each category

**What goes wrong with bad data:**

If you train a "pet detector" only on golden retrievers, it will think every dog is a golden retriever — or worse, it might not recognize a poodle as a dog at all. This is called **distribution mismatch** — the training data doesn't match reality.

**Math Connection (ML1 — Foundational):**

The **mean** (average) tells you what's "typical." But it can be misleading.

*Worked example:*
```
Incomes: $30K, $32K, $28K, $35K, $31K, $29K, $33K, $30K, $27K, $1,000K

Mean = ($30K + $32K + ... + $1,000K) / 10 = $127.5K
Median = $30.5K (middle value when sorted)
```

The mean says $127.5K, but 9 out of 10 people earn around $30K! One outlier (the millionaire) dragged the mean up. The **median** (middle value) is more robust: $30.5K.

```python
import numpy as np

# Income data with one outlier
incomes = [30, 32, 28, 35, 31, 29, 33, 30, 27, 1000]  # in thousands

mean = np.mean(incomes)
median = np.median(incomes)

print(f"Incomes: {incomes}")
print(f"Mean:   ${mean:.1f}K")     # → $127.5K (misleading!)
print(f"Median: ${median:.1f}K")   # → $30.5K (representative!)

# For AI: if your training data has outliers,
# the model might learn the wrong "average"
```

**Math Connection (ML2 — Algebra & Functions):**

**Variance** measures how spread out data is: σ² = Σ(xᵢ - μ)² / n

**Standard deviation** is √variance — in the same units as the data.

```python
import numpy as np

# Two classes of test scores — same mean, different spread
class_a = [85, 90, 88, 92, 86, 89, 91, 87, 88, 90]
class_b = [50, 100, 70, 95, 60, 99, 55, 98, 65, 93]

print(f"Class A: mean={np.mean(class_a):.1f}, std={np.std(class_a):.1f}")
print(f"Class B: mean={np.mean(class_b):.1f}, std={np.std(class_b):.1f}")

# Class A: tight cluster (low variance) — predictable
# Class B: all over the place (high variance) — unpredictable
# An AI model trained on Class A will be very confident.
# An AI model trained on Class B will be less certain.
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Kaggle Intro to Data | Free micro-course | https://www.kaggle.com/learn/intro-to-programming |
| Statistics Basics — Khan Academy | Interactive course | https://www.khanacademy.org/math/statistics-probability |
| Google Sheets — Data Exploration | Free tool | https://sheets.google.com |
| How to Lie with Statistics — summary | Article | https://www.jbstatistics.com |
| Seeing Theory — Visual Probability | Interactive | https://seeing-theory.brown.edu |
| Data Literacy — Gapminder | Interactive tool | https://www.gapminder.org/tools |

---

### Lesson 12: How AI Learns from Data (The Big Picture)

Machine learning is the process of finding patterns in data and using those patterns to make predictions on new data. The core loop is: **see examples → find the pattern → predict on new data → check how wrong you were → adjust → repeat.**


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 620 420" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .sl-box { fill: #eff6ff; stroke: #3b82f6; stroke-width: 2; rx: 8; }
      .sl-box-data { fill: #f0fdf4; stroke: #10b981; stroke-width: 2; rx: 8; }
      .sl-box-loss { fill: #fef2f2; stroke: #ef4444; stroke-width: 2; rx: 8; }
      .sl-box-update { fill: #f5f3ff; stroke: #8b5cf6; stroke-width: 2; rx: 8; }
      .sl-arrow { stroke: #64748b; stroke-width: 2; fill: none; marker-end: url(#sl-arrow); }
      .sl-label { font-family: 'Inter', sans-serif; font-size: 13px; fill: #0f172a; text-anchor: middle; font-weight: 600; }
      .sl-sublabel { font-family: 'Inter', sans-serif; font-size: 10px; fill: #64748b; text-anchor: middle; }
      .sl-note { font-family: 'Inter', sans-serif; font-size: 11px; fill: #94a3b8; text-anchor: middle; font-style: italic; }
      @media (prefers-color-scheme: dark) {
        .sl-box { fill: #1e3a5f; stroke: #60a5fa;         .sl-label { fill: #e2e8f0; }
      }
        .sl-box-data { fill: #164e3f; stroke: #34d399; }
        .sl-box-loss { fill: #4c0519; stroke: #fb7185; }
        .sl-box-update { fill: #2e1065; stroke: #a78bfa; }
        .sl-label { fill: #c9d1d9; }
        .sl-sublabel { fill: #8b949e; }
        .sl-note { fill: #8b949e; }
        .sl-arrow { stroke: #8b949e; }
      }
    </style>
    <marker id="sl-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#64748b"/>
    </marker>
  </defs>

  <!-- Row 1: Training Data (top center) -->
  <rect x="230" y="20" width="160" height="60" class="sl-box-data"/>
  <text x="310" y="48" class="sl-label">Training Data</text>
  <text x="310" y="65" class="sl-sublabel">inputs + correct labels</text>

  <!-- Arrow down -->
  <path d="M 310 80 L 310 110" class="sl-arrow"/>

  <!-- Row 2: Model (left) → Prediction (right) -->
  <rect x="60" y="110" width="140" height="60" class="sl-box"/>
  <text x="130" y="138" class="sl-label">Model</text>
  <text x="130" y="155" class="sl-sublabel">current weights</text>

  <path d="M 200 140 L 260 140" class="sl-arrow"/>

  <rect x="260" y="110" width="140" height="60" class="sl-box"/>
  <text x="330" y="138" class="sl-label">Prediction</text>
  <text x="330" y="155" class="sl-sublabel">model output</text>

  <!-- Arrow right to Compare -->
  <path d="M 400 140 L 440 140" class="sl-arrow"/>

  <rect x="440" y="110" width="130" height="60" class="sl-box"/>
  <text x="505" y="138" class="sl-label">Compare</text>
  <text x="505" y="155" class="sl-sublabel">prediction vs. label</text>

  <!-- Arrow down to Loss -->
  <path d="M 505 170 L 505 210" class="sl-arrow"/>

  <!-- Row 3: Loss (right) -->
  <rect x="440" y="210" width="130" height="60" class="sl-box-loss"/>
  <text x="505" y="238" class="sl-label">Loss</text>
  <text x="505" y="255" class="sl-sublabel">how wrong?</text>

  <!-- Arrow down to Update -->
  <path d="M 505 270 L 505 310" class="sl-arrow"/>

  <!-- Row 4: Update Weights (right) -->
  <rect x="440" y="310" width="130" height="60" class="sl-box-update"/>
  <text x="505" y="338" class="sl-label">Update Weights</text>
  <text x="505" y="355" class="sl-sublabel">gradient descent</text>

  <!-- Arrow left and up back to Model -->
  <path d="M 440 340 L 130 340 L 130 170" class="sl-arrow"/>

  <!-- Repeat label on the return arrow -->
  <text x="285" y="332" class="sl-sublabel">repeat with next batch</text>

  <!-- Bottom note -->
  <text x="310" y="400" class="sl-note">This loop runs thousands of times until the model learns the patterns</text>
</svg>
<div class="diagram-caption">Figure: Figure: Supervised learning loop showing how AI learns from labeled training data</div>
</div>

**The simplest possible example — linear regression by hand:**

Suppose you have data on hours studied vs. exam score:

| Hours Studied | Exam Score |
|---|---|
| 1 | 50 |
| 2 | 55 |
| 3 | 65 |
| 4 | 70 |
| 5 | 80 |

You can see the pattern: more hours → higher score. A line y = mx + b fits this data. The AI's job is to find the best m (slope) and b (intercept).

```python
import numpy as np

# Training data
hours = np.array([1, 2, 3, 4, 5])
scores = np.array([50, 55, 65, 70, 80])

# Method 1: Guess and check (what AI does, but smarter)
m_guess = 7    # slope: each hour adds 7 points
b_guess = 45   # base score with 0 hours

predictions = m_guess * hours + b_guess
errors = scores - predictions
total_error = np.sum(errors ** 2)  # sum of squared errors

print("Our guess: score = 7 × hours + 45")
print(f"Predictions: {predictions}")
print(f"Actual:      {scores}")
print(f"Errors:      {errors}")
print(f"Total squared error: {total_error}")

# Method 2: Use the math formula to find the BEST line
m_best = np.sum((hours - hours.mean()) * (scores - scores.mean())) / np.sum((hours - hours.mean())**2)
b_best = scores.mean() - m_best * hours.mean()

print(f"\nBest line: score = {m_best:.1f} × hours + {b_best:.1f}")

best_predictions = m_best * hours + b_best
best_error = np.sum((scores - best_predictions) ** 2)
print(f"Best total squared error: {best_error:.1f}")

# Predict for a new student who studies 6 hours
new_prediction = m_best * 6 + b_best
print(f"\nPrediction for 6 hours: {new_prediction:.1f}")
```

**Math Connection (ML1 — Foundational):**

The model's error is just how far off each prediction is. If the model predicts 52 but the answer is 50, the error is |52 - 50| = 2.

We square the errors (2² = 4) so that big errors count more than small ones, and negative errors don't cancel positive ones.

**Training vs. test data:** If you memorize the answers to a practice test, you'll ace that exact test — but you haven't actually learned. AI has the same problem. That's why we always hold out some data (the "test set") that the model never sees during training. Performance on the test set tells us if the model truly learned the pattern, or just memorized the answers.

**Math Connection (ML2 — Algebra & Functions):**

The line y = mx + b is a **function**. In AI terminology: m is the **weight** and b is the **bias**. The model "learns" by finding the weight and bias that **minimize** the total squared error. This minimization is called **optimization** — a concept at the heart of all AI.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Google Teachable Machine | Interactive (no code) | https://teachablemachine.withgoogle.com |
| Machine Learning for Kids | Interactive platform | https://machinelearningforkids.co.uk |
| StatQuest — Machine Learning Fundamentals | Video playlist | https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF |
| Linear Regression — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/statistics-probability/describing-relationships-quantitative-data |
| Desmos Graphing Calculator | Free tool | https://www.desmos.com/calculator |
| MLPlayground — Visual ML | Interactive | https://ml-playground.com |
| Tensorflow Playground | Interactive neural net | https://playground.tensorflow.org |

**Week 4 Project:** Using Google Teachable Machine, train 3 different classifiers (pick topics you care about — hand signs, emotions, objects). For each one, document: how many examples you used, what went wrong, and how you fixed it. Include one deliberate failure (biased or too little data) and explain why it failed using the math concepts from this week.

---

