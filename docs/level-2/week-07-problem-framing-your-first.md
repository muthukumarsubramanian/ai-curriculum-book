## Week 7: Problem Framing & Your First ML Algorithm

### Lesson 19: Framing an AI Problem

The difference between someone who says "I want to use AI for healthcare" and an engineer who says "I want to classify chest X-rays as normal or pneumonia with >90% recall using a CNN trained on the NIH ChestX-ray14 dataset" is **problem framing**. It's the most important skill in applied AI — and the one most often skipped.

A well-framed problem has four components:
1. **Input (X):** What data goes into the model? (e.g., a 224×224 pixel chest X-ray image)
2. **Output (Y):** What should the model predict? (e.g., "normal" or "pneumonia")
3. **Success metric:** How do we measure if the model is good enough? (e.g., recall > 90%)
4. **Baseline:** What's the simplest approach we're trying to beat? (e.g., random guessing = 50%)

**The Three Paradigms of Machine Learning:**

**Supervised learning:** You give the model labeled examples — "this image is a cat, this one is a dog" — and it learns to predict labels for new, unseen examples. This is the most common type and includes classification (predict a category) and regression (predict a number).

**Unsupervised learning:** No labels. The model finds hidden structure in data on its own — grouping similar customers, detecting unusual transactions, or reducing the number of variables. You'll explore this in Lesson 34 (Clustering & PCA).

**Reinforcement learning:** An agent learns by trial and error in an environment, receiving rewards for good actions and penalties for bad ones. This is how AlphaGo learned to play Go and how robots learn to walk. It's powerful but requires many iterations and is harder to set up.

**Math Connection (ML2 — Algebra & Functions):**

Every ML model is fundamentally a **function**: y = f(x). In algebra, you learned that a function maps an input to an output. An AI model does the same thing — it learns a function from data.

- For **classification**: f maps an input to a category. f(chest_xray) → "pneumonia" or "normal"
- For **regression**: f maps an input to a number. f(house_features) → $425,000

*Worked example — the accuracy trap:*

A hospital wants a model to detect cancer. In their dataset, 90% of patients are healthy and 10% have cancer.

A model that **always says "no cancer"** achieves 90% accuracy — sounds great, right? But it misses every single cancer patient. This is called the **accuracy paradox**.

Better metrics for imbalanced data:
- **Precision** = true positives / (true positives + false positives) = "Of everyone I flagged, how many actually have it?"
- **Recall** = true positives / (true positives + false negatives) = "Of everyone who has it, how many did I catch?"
- For cancer detection, **recall** matters most — you'd rather flag some healthy patients (lower precision) than miss a cancer patient (low recall).

```python
# The accuracy paradox in action
total_patients = 1000
cancer_patients = 100   # 10%
healthy_patients = 900  # 90%

# Model 1: Always says "no cancer"
model1_correct = healthy_patients  # Gets all healthy right, misses all cancer
model1_accuracy = model1_correct / total_patients
model1_recall = 0 / cancer_patients  # Catches 0 out of 100 cancer patients

# Model 2: Actually tries to detect cancer
true_positives = 85    # Correctly identifies 85 of 100 cancer patients
false_positives = 50   # Incorrectly flags 50 healthy patients
true_negatives = 850   # Correctly identifies 850 healthy patients
false_negatives = 15   # Misses 15 cancer patients

model2_accuracy = (true_positives + true_negatives) / total_patients
model2_precision = true_positives / (true_positives + false_positives)
model2_recall = true_positives / (true_positives + false_negatives)

print(f"Model 1 (always 'no cancer'):")
print(f"  Accuracy: {model1_accuracy:.1%}  |  Recall: {model1_recall:.1%}")
print(f"\nModel 2 (actual detector):")
print(f"  Accuracy: {model2_accuracy:.1%}  |  Precision: {model2_precision:.1%}  |  Recall: {model2_recall:.1%}")
# Model 1: 90.0% accuracy, 0.0% recall — useless!
# Model 2: 93.5% accuracy, 63.0% precision, 85.0% recall — actually useful
```

**Framing practice:** Take any vague AI idea and make it concrete:

| Vague Idea | Input (X) | Output (Y) | Metric | Type |
|---|---|---|---|---|
| "AI for music" | Audio spectrogram | Genre label | Accuracy | Classification |
| "AI for weather" | Temperature, humidity, pressure (time series) | Tomorrow's high temp | MAE (°F) | Regression |
| "AI for spam" | Email text | Spam / Not spam | F1-score | Classification |
| "AI for recommendations" | User watch history | List of movies to suggest | Click-through rate | Ranking |

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| ML Problem Framing — Google | Free course | https://developers.google.com/machine-learning/problem-framing |
| Kaggle Datasets | Dataset repository | https://www.kaggle.com/datasets |
| Hugging Face Datasets | Dataset repository | https://huggingface.co/datasets |
| UCI ML Repository | Dataset repository | https://archive.ics.uci.edu |
| Google Dataset Search | Search engine | https://datasetsearch.research.google.com |
| StatQuest: ML Fundamentals | Video playlist | https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF |

---

### Lesson 20: k-Nearest Neighbors — Your First Real Algorithm

k-Nearest Neighbors (k-NN) is the most intuitive ML algorithm: **to classify something new, look at what it's closest to**. If you move to a new neighborhood and 4 of your 5 nearest neighbors are dog people, you're probably in dog-people territory. That's k-NN.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 500" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <style>
          .knn-axis { stroke: #64748b; stroke-width: 1.5; }
          .knn-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .knn-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .knn-line { stroke: #94a3b8; stroke-width: 1; stroke-dasharray: 4,3; }
          @media (prefers-color-scheme: dark) {
            .knn-axis { stroke: #94a3b8;         .knn-label { fill: #94a3b8; }
        .knn-title { fill: #e2e8f0; }
      }
            .knn-label { fill: #94a3b8; }
            .knn-title { fill: #e2e8f0; }
            .knn-line { stroke: #475569; }
                  .knn-title { fill: #e2e8f0; }
      }
        </style>
      </defs>

      <!-- Background -->
      <rect width="600" height="500" fill="white"/>
      <rect width="600" height="500" fill="none" style="display:none"/>

      <!-- Title -->
      <text x="300" y="30" text-anchor="middle" class="knn-title">k-NN Classification (k=3)</text>

      <!-- Axes -->
      <line x1="60" y1="60" x2="60" y2="430" class="knn-axis"/>
      <line x1="60" y1="430" x2="560" y2="430" class="knn-axis"/>
      <text x="310" y="470" text-anchor="middle" class="knn-label">Feature 1</text>
      <text x="25" y="245" text-anchor="middle" class="knn-label" transform="rotate(-90,25,245)">Feature 2</text>

      <!-- Class A points (blue circles) - spread out, far from new point -->
      <circle cx="110" cy="350" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="140" cy="310" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="100" cy="280" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="170" cy="370" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="130" cy="240" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="160" cy="200" r="7" fill="#3b82f6" opacity="0.8"/>
      <!-- 2 nearest Class A neighbors (blue) close to new point -->
      <circle cx="220" cy="180" r="7" fill="#3b82f6" opacity="0.8"/>
      <circle cx="240" cy="260" r="7" fill="#3b82f6" opacity="0.8"/>

      <!-- Class B points (green circles) - spread out, far from new point -->
      <circle cx="430" cy="160" r="7" fill="#10b981" opacity="0.8"/>
      <circle cx="460" cy="200" r="7" fill="#10b981" opacity="0.8"/>
      <circle cx="400" cy="130" r="7" fill="#10b981" opacity="0.8"/>
      <circle cx="480" cy="140" r="7" fill="#10b981" opacity="0.8"/>
      <circle cx="500" cy="250" r="7" fill="#10b981" opacity="0.8"/>
      <circle cx="440" cy="300" r="7" fill="#10b981" opacity="0.8"/>
      <!-- 1 nearest Class B neighbor (green) close to new point -->
      <circle cx="340" cy="200" r="7" fill="#10b981" opacity="0.8"/>

      <!-- k=3 neighbor circle (dashed) centered on new point -->
      <circle cx="280" cy="220" r="120" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="8,4"/>

      <!-- Distance lines from new point to 3 nearest neighbors -->
      <line x1="280" y1="220" x2="220" y2="180" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
      <line x1="280" y1="220" x2="240" y2="260" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
      <line x1="280" y1="220" x2="340" y2="200" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>

      <!-- New point (star/diamond shape) -->
      <polygon points="280,200 292,216 280,232 268,216" fill="#f59e0b" stroke="#d97706" stroke-width="2"/>
      <text x="295" y="215" class="knn-label" font-size="11px" fill="#d97706">New point</text>

      <!-- k=3 label on circle -->
      <text x="280" y="96" text-anchor="middle" class="knn-label" fill="#d97706" font-weight="bold">k=3 neighbors</text>

      <!-- Legend -->
      <rect x="380" y="370" width="170" height="80" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>
      <circle cx="400" cy="390" r="6" fill="#3b82f6" opacity="0.8"/>
      <text x="412" y="394" class="knn-label">Class A (Blue)</text>
      <circle cx="400" cy="412" r="6" fill="#10b981" opacity="0.8"/>
      <text x="412" y="416" class="knn-label">Class B (Green)</text>
      <polygon points="400,427 408,437 400,447 392,437" fill="#f59e0b" stroke="#d97706" stroke-width="1.5"/>
      <text x="412" y="441" class="knn-label">Query point</text>

      <!-- Prediction label -->
      <text x="280" y="390" text-anchor="middle" class="knn-label" font-size="13px">
        2 Blue, 1 Green → Predict: <tspan fill="#3b82f6" font-weight="bold">Class A</tspan>
      </text>
    </svg>
<div class="diagram-caption">Figure: Figure: k-NN classifier finds 3 nearest neighbors and assigns class by majority vote</div>
</div>

Unlike most ML algorithms, k-NN has **no training step**. It simply memorizes all the data. When a new point arrives, it calculates the distance to every stored point, finds the k closest ones, and takes a majority vote. This makes it a **lazy learner** — it does all the work at prediction time.

**How k-NN works, step by step:**

1. Store all training data (features + labels)
2. New point arrives — calculate distance from it to every training point
3. Sort by distance, take the k closest neighbors
4. Majority vote: whatever label appears most among the k neighbors is the prediction

**The role of k:** This single parameter controls the model's behavior dramatically:
- **k = 1**: classify based on the single closest point. Very sensitive to noise — one mislabeled point can flip predictions.
- **k = 5**: smoother boundaries, more robust. The majority vote filters out individual noise.
- **k = n (all data)**: always predicts the most common class overall — ignores local structure entirely.

**Math Connection (ML1 — Foundational):**

Distance on a number line: how far apart are 3 and 7? |7 - 3| = 4. That's distance in one dimension.

The vote is just counting: with k=5 neighbors, if 3 say "cat" and 2 say "dog", the answer is "cat." Majority wins.

**Math Connection (ML2 — Algebra & Functions):**

**Euclidean distance** in 2D — the same formula from geometry class:

d = √((x₂ - x₁)² + (y₂ - y₁)²)

*Worked example:* You have three flowers with petal length and width measured. A new flower appears at (4.5, 1.5). Which class is it?

| Flower | Petal Length | Petal Width | Class |
|---|---|---|---|
| A | 1.4 | 0.2 | Setosa |
| B | 4.7 | 1.4 | Versicolor |
| C | 5.9 | 2.1 | Virginica |

Distance to A: √((4.5-1.4)² + (1.5-0.2)²) = √(9.61 + 1.69) = √11.3 ≈ 3.36
Distance to B: √((4.5-4.7)² + (1.5-1.4)²) = √(0.04 + 0.01) = √0.05 ≈ 0.22
Distance to C: √((4.5-5.9)² + (1.5-2.1)²) = √(1.96 + 0.36) = √2.32 ≈ 1.52

With k=1, the nearest neighbor is B (Versicolor) → prediction: **Versicolor**.

**Extension to many dimensions**: with 10 features, distance = √(Σ(aᵢ - bᵢ)²) for i=1 to 10. Same formula, just more terms under the square root.

**Math Connection (ML3 — Advanced):**

**Other distance metrics** exist because Euclidean distance isn't always the best choice:

- **Manhattan distance** = Σ|aᵢ - bᵢ| — like navigating a city grid, you can only move along streets, not diagonally
- **Cosine similarity** = (A · B) / (|A| × |B|) — measures the *angle* between vectors, ignoring magnitude. Two documents about the same topic will be similar even if one is twice as long.

**Feature scaling is critical**: if height is in cm (150–190) and weight in kg (50–100), height dominates the distance calculation simply because its numbers are bigger. **Z-score normalization** fixes this: z = (x - μ) / σ for each feature, putting everything on the same scale.

```python
import numpy as np

# k-NN from scratch — see exactly how it works
def knn_predict(X_train, y_train, new_point, k=3):
    """Classify new_point using k-nearest neighbors."""
    # Step 1: Calculate distance to every training point
    distances = []
    for i in range(len(X_train)):
        d = np.sqrt(np.sum((X_train[i] - new_point) ** 2))
        distances.append((d, y_train[i]))
    
    # Step 2: Sort by distance, take k closest
    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]
    
    # Step 3: Majority vote
    labels = [label for _, label in k_nearest]
    prediction = max(set(labels), key=labels.count)
    
    return prediction, k_nearest

# Iris-like data: petal_length, petal_width
X_train = np.array([
    [1.4, 0.2], [1.3, 0.3], [1.5, 0.1],  # Setosa
    [4.7, 1.4], [4.5, 1.5], [4.9, 1.3],  # Versicolor
    [5.9, 2.1], [6.0, 1.8], [5.8, 2.2],  # Virginica
])
y_train = ['Setosa', 'Setosa', 'Setosa',
           'Versicolor', 'Versicolor', 'Versicolor',
           'Virginica', 'Virginica', 'Virginica']

# Classify a new flower
new_flower = np.array([4.6, 1.5])
pred, neighbors = knn_predict(X_train, y_train, new_flower, k=3)
print(f"New flower {new_flower} → Predicted: {pred}")
print(f"3 nearest neighbors:")
for dist, label in neighbors:
    print(f"  {label}: distance = {dist:.3f}")

# Now with scikit-learn (production code):
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Always scale features first!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_scaled, y_train)

new_scaled = scaler.transform([new_flower])
print(f"\nscikit-learn prediction: {knn.predict(new_scaled)[0]}")
```

**The curse of dimensionality:** In 2-3 dimensions, k-NN works beautifully. But in high dimensions (100+ features), something strange happens: all points become roughly equidistant. The concept of "nearest" becomes meaningless. This is why k-NN is rarely used with raw high-dimensional data — you need **feature selection** or **dimensionality reduction** first (covered in Level 3).

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| k-NN Clearly Explained — StatQuest | Video (7 min) | https://www.youtube.com/watch?v=HVXime0nQeI |
| Intro to ML — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/intro-to-machine-learning |
| scikit-learn k-NN Tutorial | Documentation | https://scikit-learn.org/stable/modules/neighbors.html |
| Bias-Variance Tradeoff — MLU Explain | Interactive | https://mlu-explain.github.io/bias-variance/ |
| Distance Formula — Khan Academy | Interactive | https://www.khanacademy.org/math/geometry/hs-geo-analytic-geometry/hs-geo-distance-and-midpoints/v/distance-formula |
| Google ML Crash Course — First Steps | Free course | https://developers.google.com/machine-learning/crash-course |

---

### Lesson 21: Linear Regression — Drawing the Best Line

Remember **y = mx + b** from algebra? That equation is the foundation of most machine learning. In ML, we just rename the parts: m becomes a **weight** (how important a feature is), x becomes a **feature** (input data), b becomes the **bias** (baseline prediction), and y becomes the **prediction**. Linear regression finds the best values for m and b so that the line fits the data as closely as possible.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 500" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .lr-axis { stroke: #94a3b8; stroke-width: 2; }
      .lr-point { stroke-width: 1.5; }
      .lr-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #64748b; text-anchor: middle; }
      .lr-title { font-family: 'Inter', sans-serif; font-size: 14px; fill: #334155; font-weight: 600; }
      .lr-equation { font-family: 'JetBrains Mono', monospace; font-size: 12px; fill: #3b82f6; font-weight: 600; }
      .lr-error { font-family: 'Inter', sans-serif; font-size: 11px; fill: #ef4444; font-weight: 600; }
      @media (prefers-color-scheme: dark) {
        .lr-axis { stroke: #475569;         .lr-title { fill: #cbd5e1; }
      }
        .lr-label { fill: #94a3b8; }
        .lr-title { fill: #cbd5e1; }
        .lr-equation { fill: #60a5fa; }
        .lr-error { fill: #fca5a5; }
      }
    </style>
  </defs>
  <!-- Title -->
  <text x="300" y="25" class="lr-title">Linear Regression: Best-Fit Line</text>
  <!-- Axes -->
  <line x1="60" y1="420" x2="550" y2="420" class="lr-axis"/>
  <line x1="60" y1="50" x2="60" y2="420" class="lr-axis"/>
  <text x="570" y="425" class="lr-label">X</text>
  <text x="25" y="30" class="lr-label">Y</text>

  <!-- Data points -->
  <circle cx="100" cy="380" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="150" cy="340" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="170" cy="310" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="220" cy="280" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="250" cy="240" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="310" cy="180" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="360" cy="130" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="420" cy="100" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="470" cy="70" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>
  <circle cx="510" cy="60" r="5" fill="#3b82f6" opacity="0.7" class="lr-point"/>

  <!-- Best-fit line -->
  <line x1="60" y1="430" x2="550" y2="50" stroke="#3b82f6" stroke-width="2.5"/>

  <!-- Residual lines (vertical dashed lines from points to line) -->
  <!-- Point at (150, 340) -->
  <line x1="150" y1="340" x2="150" y2="363" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="4,4"/>
  <text x="155" y="355" class="lr-error">error</text>

  <!-- Point at (250, 240) -->
  <line x1="250" y1="240" x2="250" y2="263" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="4,4"/>

  <!-- Point at (420, 100) -->
  <line x1="420" y1="100" x2="420" y2="113" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="4,4"/>

  <!-- Equation label -->
  <text x="80" y="460" class="lr-equation">y = mx + b</text>
</svg>
<div class="diagram-caption">Figure: Figure: Linear regression fits a line through data points, minimizing residual errors</div>
</div>

This is your first **regression** algorithm — it predicts a continuous number (like price, temperature, or score) rather than a category.

**The core idea:** Given data points scattered on a graph, find the straight line that minimizes the total error between the line's predictions and the actual values.

**What makes a line "best"?**

Imagine 5 houses with their square footage and sale price:

| Sqft (x) | Price in $K (y) |
|---|---|
| 800 | 150 |
| 1200 | 220 |
| 1500 | 280 |
| 2000 | 350 |
| 2500 | 410 |

You could draw many lines through this data. For any line y = mx + b, the **residual** for each point is the vertical distance between the actual price and the line's prediction: residual = actual - predicted.

The **best** line minimizes the **Sum of Squared Errors (SSE)**:

SSE = Σ(actualᵢ - predictedᵢ)²

Why squared? Because some residuals are positive (above the line) and some negative (below). Squaring makes them all positive and penalizes large errors disproportionately — a single prediction that's off by $100K hurts more than ten predictions off by $10K each.

**Math Connection (ML2 — Algebra & Functions):**

*Worked example — fitting a line by hand:*

For our house data, let's try the line y = 0.16x + 30 (price = $160 per sqft + $30K base):

| Sqft | Actual ($K) | Predicted ($K) | Residual | Residual² |
|---|---|---|---|---|
| 800 | 150 | 158 | -8 | 64 |
| 1200 | 220 | 222 | -2 | 4 |
| 1500 | 280 | 270 | 10 | 100 |
| 2000 | 350 | 350 | 0 | 0 |
| 2500 | 410 | 430 | -20 | 400 |

SSE = 64 + 4 + 100 + 0 + 400 = **568**

A different line y = 0.15x + 35 might give SSE = 520. The algorithm tries every possible line (mathematically, not by brute force) and finds the one with the absolute minimum SSE.

**Math Connection (ML3 — Advanced):**

The optimal weights can be calculated directly using the **normal equation**:

w = (XᵀX)⁻¹Xᵀy

This uses matrix transpose (Xᵀ), matrix multiplication, and matrix inverse — all linear algebra concepts you'll dive deep into in Level 4. For now, know that this formula gives you the mathematically perfect solution in one step.

**R² score** measures how good your model is: R² = 1 - (SSE / SST), where SST = Σ(yᵢ - ȳ)² is the total variance. R² = 1.0 means perfect predictions. R² = 0 means your model is no better than just guessing the mean every time. R² can even be negative if your model is worse than guessing.

**Multiple regression**: with 2+ features (e.g., sqft AND bedrooms AND age), you fit a **hyperplane** instead of a line: y = w₁x₁ + w₂x₂ + w₃x₃ + b. Same math, higher dimensions.

```python
import numpy as np

# Linear regression from scratch — see every step
# Data: square footage → price ($K)
X = np.array([800, 1200, 1500, 2000, 2500], dtype=float)
y = np.array([150, 220, 280, 350, 410], dtype=float)

# Method 1: Manual calculation using the closed-form solution
# For simple linear regression: y = mx + b
# m = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)²
# b = ȳ - m * x̄
x_mean, y_mean = np.mean(X), np.mean(y)
m = np.sum((X - x_mean) * (y - y_mean)) / np.sum((X - x_mean) ** 2)
b = y_mean - m * x_mean

print(f"Best fit line: price = {m:.4f} × sqft + {b:.2f}")
print(f"Interpretation: each extra sqft adds ${m*1000:.0f} to the price")
print(f"Base price (0 sqft): ${b*1000:,.0f}")

# Calculate predictions and errors
predictions = m * X + b
residuals = y - predictions
sse = np.sum(residuals ** 2)
ss_total = np.sum((y - y_mean) ** 2)
r_squared = 1 - (sse / ss_total)

print(f"\nResiduals: {np.round(residuals, 1)}")
print(f"SSE: {sse:.1f}")
print(f"R² score: {r_squared:.4f}")  # Should be close to 1.0

# Predict a new house
new_sqft = 1800
predicted_price = m * new_sqft + b
print(f"\nPredicted price for {new_sqft} sqft: ${predicted_price:.0f}K")

# Method 2: scikit-learn (what you'll use in practice)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X.reshape(-1, 1), y)
print(f"\nscikit-learn: price = {model.coef_[0]:.4f} × sqft + {model.intercept_:.2f}")
print(f"R² = {model.score(X.reshape(-1, 1), y):.4f}")
```

**Week 7 Project:** Build a complete ML pipeline: load data → EDA → train k-NN or linear regression → evaluate. Compare against a "dumb baseline" (always predict the average). How much better is your model?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Linear Regression — StatQuest | Video (27 min) | https://www.youtube.com/watch?v=7ArmBVF2dCs |
| Linear Regression — Khan Academy | Interactive | https://www.khanacademy.org/math/statistics-probability/describing-relationships-quantitative-data/introduction-to-trend-lines/v/fitting-a-line-to-data |
| Intermediate ML — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/intermediate-machine-learning |
| Desmos Regression Tool | Interactive tool | https://www.desmos.com/calculator |
| scikit-learn Linear Regression | Documentation | https://scikit-learn.org/stable/modules/linear_model.html |
| Google ML Crash Course — Linear Regression | Free course | https://developers.google.com/machine-learning/crash-course/linear-regression |

---

