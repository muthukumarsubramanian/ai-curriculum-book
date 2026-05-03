## Week 13: Classical ML Algorithms Deep Dive

### Lesson 36: Decision Trees — Transparent AI

Decision trees make decisions the way humans do: by asking a series of yes/no questions. "Is temperature > 30°C? → Yes → Is humidity > 80%? → Yes → Predict: rain." Unlike neural networks (which are black boxes), you can look at a decision tree and **understand exactly why** it made a prediction. This makes them essential in regulated industries like healthcare and finance where you must explain your decisions.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 320" xmlns="http://www.w3.org/2000/svg" style="max-width: 560px;">
  <defs>
    <style>
      .dt-decision { font-family: Inter, sans-serif; font-size: 12px; fill: white; font-weight: 600; }
      .dt-leaf { font-family: Inter, sans-serif; font-size: 12px; fill: white; font-weight: 600; }
      .dt-branch { font-family: Inter, sans-serif; font-size: 11px; fill: #1f2937; }
      @media (prefers-color-scheme: dark) {
        .dt-decision { fill: white;         .dt-branch { fill: #c9d1d9; }
      }
        .dt-leaf { fill: white; }
        .dt-branch { fill: #c9d1d9; }
      }
    </style>
  </defs>

  <!-- Root node -->
  <rect x="210" y="20" width="140" height="60" rx="8" fill="#3b82f6" stroke="#1e40af" stroke-width="2"/>
  <text x="280" y="55" text-anchor="middle" class="dt-decision">Age > 30?</text>

  <!-- Lines from root -->
  <line x1="210" y1="80" x2="140" y2="130" stroke="#64748b" stroke-width="2"/>
  <line x1="350" y1="80" x2="420" y2="130" stroke="#64748b" stroke-width="2"/>

  <!-- Branch labels -->
  <text x="165" y="105" class="dt-branch" font-weight="600" fill="#3b82f6">Yes</text>
  <text x="395" y="105" class="dt-branch" font-weight="600" fill="#ef4444">No</text>

  <!-- Left child (Yes) -->
  <rect x="70" y="130" width="140" height="60" rx="8" fill="#3b82f6" stroke="#1e40af" stroke-width="2"/>
  <text x="140" y="165" text-anchor="middle" class="dt-decision">Income > 50k?</text>

  <!-- Lines from left child -->
  <line x1="70" y1="190" x2="30" y2="240" stroke="#64748b" stroke-width="2"/>
  <line x1="210" y1="190" x2="250" y2="240" stroke="#64748b" stroke-width="2"/>

  <!-- Branch labels -->
  <text x="45" y="215" class="dt-branch" font-weight="600" fill="#10b981">Yes</text>
  <text x="225" y="215" class="dt-branch" font-weight="600" fill="#ef4444">No</text>

  <!-- Left leaf (Yes - Approve) -->
  <rect x="0" y="240" width="80" height="50" rx="8" fill="#10b981" stroke="#059669" stroke-width="2"/>
  <text x="40" y="270" text-anchor="middle" class="dt-leaf">Approve</text>

  <!-- Middle leaf (No - Deny) -->
  <rect x="220" y="240" width="80" height="50" rx="8" fill="#ef4444" stroke="#dc2626" stroke-width="2"/>
  <text x="260" y="270" text-anchor="middle" class="dt-leaf">Deny</text>

  <!-- Right child (No) -->
  <rect x="350" y="130" width="140" height="60" rx="8" fill="#ef4444" stroke="#dc2626" stroke-width="2"/>
  <text x="420" y="165" text-anchor="middle" class="dt-leaf">Deny</text>

  <!-- Title -->
  <text x="280" y="310" text-anchor="middle" style="font-family: Inter, sans-serif; font-size: 13px; fill: currentColor; font-weight: 600;">Binary Decision Tree (Depth 2)</text>
</svg>
<div class="diagram-caption">Figure: Figure: Decision Tree with Binary Splits</div>
</div>

**How Trees Decide Where to Split:**

At each node, the tree tries every possible split of every feature and picks the one that best separates the classes. "Best" means the child nodes are as **pure** (containing mostly one class) as possible.

**Gini Impurity** measures how "mixed" a group is:

Gini = 1 - Σ(pᵢ²)

Where pᵢ is the proportion of class i in the group.

*Worked example:*

A node contains 30 cats and 10 dogs (40 total):
- p_cat = 30/40 = 0.75, p_dog = 10/40 = 0.25
- Gini = 1 - (0.75² + 0.25²) = 1 - (0.5625 + 0.0625) = **0.375**

A pure node (40 cats, 0 dogs): Gini = 1 - (1.0² + 0²) = **0** (perfect purity)
A maximally mixed node (20 cats, 20 dogs): Gini = 1 - (0.5² + 0.5²) = **0.5** (maximum impurity)

**Information gain** is the reduction in impurity after a split:
Gain = Gini(parent) - weighted_avg(Gini(children))

The tree picks the split with the highest gain at each step.

**Math Connection (ML3 — Advanced):**

**Entropy** (from information theory) is an alternative to Gini: H = -Σ pᵢ log₂(pᵢ)

Claude Shannon invented this to measure information content. The entropy of a fair coin flip: H = -0.5 log₂(0.5) - 0.5 log₂(0.5) = 1 bit. Meaning: you need exactly 1 yes/no question to resolve the outcome.

**Logarithms in AI**: log₂ measures "how many yes/no questions do I need?" For 8 equally likely items: log₂(8) = 3 questions. For 1024 items: log₂(1024) = 10 questions. This is the same logarithm from math class — now measuring information.

```python
import numpy as np

# Decision tree math from scratch
def gini_impurity(labels):
    """Calculate Gini impurity of a group."""
    total = len(labels)
    if total == 0:
        return 0
    classes, counts = np.unique(labels, return_counts=True)
    proportions = counts / total
    return 1 - np.sum(proportions ** 2)

def information_gain(parent_labels, left_labels, right_labels):
    """Calculate information gain from a split."""
    parent_gini = gini_impurity(parent_labels)
    n = len(parent_labels)
    n_left, n_right = len(left_labels), len(right_labels)
    weighted_child = (n_left/n * gini_impurity(left_labels) + 
                      n_right/n * gini_impurity(right_labels))
    return parent_gini - weighted_child

# Example: should we split on "temperature > 25°C"?
# Parent: [rain, rain, rain, sun, sun, sun, sun, sun] → 3 rain, 5 sun
parent = ['rain']*3 + ['sun']*5

# Split 1: temperature > 25°C
left_1 = ['rain', 'rain', 'sun']          # ≤25°C
right_1 = ['rain', 'sun', 'sun', 'sun', 'sun']  # >25°C

# Split 2: humidity > 80%
left_2 = ['rain', 'rain', 'rain']         # >80% humidity
right_2 = ['sun', 'sun', 'sun', 'sun', 'sun']   # ≤80% humidity

print(f"Parent Gini:     {gini_impurity(parent):.3f}")
print(f"Split 1 (temp):  gain = {information_gain(parent, left_1, right_1):.3f}")
print(f"Split 2 (humid): gain = {information_gain(parent, left_2, right_2):.3f}")
print(f"→ Humidity split is better (higher gain = more pure children)")

# Using scikit-learn
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

iris = load_iris()
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(iris.data, iris.target)
print(f"\nIris tree accuracy: {tree.score(iris.data, iris.target):.1%}")
print(f"Feature importances: {dict(zip(iris.feature_names, np.round(tree.feature_importances_, 3)))}")
```

**The depth tradeoff:** A shallow tree (depth=2) underfits — too simple to capture patterns. A deep tree (depth=20) overfits — creates a unique path for almost every training example. Pruning (limiting depth or minimum samples per leaf) prevents overfitting.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Decision Trees — StatQuest | Video (18 min) | https://www.youtube.com/watch?v=7VeUPuFGJHk |
| Decision Trees — Google ML Course | Free module | https://developers.google.com/machine-learning/decision-forests |
| Visualizing Decision Trees — scikit-learn | Tutorial | https://scikit-learn.org/stable/modules/tree.html |
| Entropy — Khan Academy | Interactive | https://www.khanacademy.org/computing/computer-science/informationtheory/info-theory/v/intro-information-theory |
| Decision Tree Playground — R2D3 | Interactive visual | http://www.r2d3.us/visual-intro-to-machine-learning-part-1 |

---

### Lesson 37: Logistic Regression & Classification

Despite its name, logistic regression is a **classification** algorithm, not regression. It predicts the **probability** of a yes/no outcome. The key insight: take a linear equation (which can output any number from -∞ to +∞) and pass it through the **sigmoid function**, which squashes it to a probability between 0 and 1.

**The Sigmoid Function:**

σ(z) = 1 / (1 + e^(-z))

This S-shaped curve has elegant properties:
- At z = 0: output = 0.5 (coin flip — equally likely yes or no)
- Large positive z: output approaches 1 (confidently yes)
- Large negative z: output approaches 0 (confidently no)
- Always between 0 and 1 — perfect for probabilities

**How logistic regression works:** Compute z = w₁x₁ + w₂x₂ + ... + b (a linear combination, just like linear regression), then apply sigmoid to get a probability: p = σ(z). If p > 0.5, predict "yes"; otherwise "no."

**The decision boundary** is where p = 0.5, which means z = 0, which means w₁x₁ + w₂x₂ + ... + b = 0. This is a straight line (or hyperplane) that separates the classes.

**Math Connection (ML2 — Algebra & Functions):**

*Worked example — predicting exam pass/fail:*

A model learns: z = 1.5 × hours_studied - 7.5

| Hours | z = 1.5h - 7.5 | p = σ(z) | Prediction |
|---|---|---|---|
| 2 | -4.5 | 0.011 (1.1%) | Fail |
| 4 | -1.5 | 0.182 (18.2%) | Fail |
| 5 | 0.0 | 0.500 (50%) | Boundary! |
| 6 | 1.5 | 0.818 (81.8%) | Pass |
| 8 | 4.5 | 0.989 (98.9%) | Pass |

The decision boundary is at 5 hours: study more than 5 hours → model predicts pass.

**Log-odds:** Logistic regression actually models log(p/(1-p)) = wx + b. The quantity p/(1-p) is the **odds ratio** — used in sports betting ("3 to 1 odds") and medicine ("odds ratio of 2.5 for smokers").

**Math Connection (ML3 — Advanced):**

**Cross-entropy loss** is how logistic regression trains:

Loss = -[y × log(p) + (1-y) × log(1-p)]

When the true label y=1 and the model predicts p=0.99: Loss = -log(0.99) = 0.01 (tiny — correct and confident)
When y=1 and model predicts p=0.01: Loss = -log(0.01) = 4.6 (huge — wrong and confident)

The logarithm makes confident wrong answers **extremely** expensive. This encourages the model to be calibrated — if it says 80%, it should be right about 80% of the time.

```python
import numpy as np

# The sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Plot sigmoid values
z_values = np.array([-6, -4, -2, -1, 0, 1, 2, 4, 6])
for z in z_values:
    p = sigmoid(z)
    bar = "█" * int(p * 30)
    print(f"  z={z:+3d} → p={p:.4f} {bar}")

# Logistic regression from scratch
print("\n=== Logistic Regression: Predict Pass/Fail ===")
# Training data: hours studied → pass (1) or fail (0)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)

# Gradient descent
w, b = 0.0, 0.0
lr = 0.1

for epoch in range(1000):
    z = w * X + b
    p = sigmoid(z)
    
    # Cross-entropy loss
    loss = -np.mean(y * np.log(p + 1e-8) + (1-y) * np.log(1-p + 1e-8))
    
    # Gradients
    dw = np.mean((p - y) * X)
    db = np.mean(p - y)
    
    w -= lr * dw
    b -= lr * db

print(f"Learned: z = {w:.3f} × hours + {b:.3f}")
print(f"Decision boundary: hours = {-b/w:.1f}")

# Predictions
for hours in [3, 5, 5.5, 7]:
    prob = sigmoid(w * hours + b)
    print(f"  {hours} hours → {prob:.1%} chance of passing → {'Pass' if prob > 0.5 else 'Fail'}")

# Cross-entropy loss: why confident wrong answers are costly
print("\n=== Cross-Entropy Loss Examples ===")
for true_label, predicted_prob in [(1, 0.99), (1, 0.8), (1, 0.5), (1, 0.1), (1, 0.01)]:
    loss = -(true_label * np.log(predicted_prob))
    print(f"  True=1, Predicted={predicted_prob:.2f} → Loss={loss:.3f}")
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Logistic Regression — StatQuest | Video (16 min) | https://www.youtube.com/watch?v=yIYKR4sgzI8 |
| Sigmoid Function — Khan Academy | Interactive | https://www.khanacademy.org/science/ap-biology/ecology-ap/population-ecology-ap/a/exponential-logistic-growth |
| Cross-Entropy Loss — StatQuest | Video (12 min) | https://www.youtube.com/watch?v=6ArSys5qHAU |
| Logistic Regression — scikit-learn | Documentation | https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression |
| Logistic Regression — Google ML Course | Free module | https://developers.google.com/machine-learning/crash-course/logistic-regression |

---

### Lesson 38: Ensemble Methods — Strength in Numbers

If you ask one person to guess the number of jellybeans in a jar, they might be way off. But if you average the guesses of 100 people, the result is surprisingly accurate. This is the **wisdom of crowds** — and it's exactly why ensemble methods work. Instead of relying on one model, train many and combine their predictions.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 240" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .em-label { font-family: Inter, sans-serif; font-size: 12px; fill: #1f2937; font-weight: 600; }
      .em-value { font-family: "JetBrains Mono", monospace; font-size: 12px; fill: white; font-weight: 600; }
      .em-process { font-family: Inter, sans-serif; font-size: 11px; fill: #1f2937; }
      .em-arrow { stroke: #d1d5db; stroke-width: 2; fill: none; }
      @media (prefers-color-scheme: dark) {
        .em-label { fill: #c9d1d9;         .em-process { fill: #c9d1d9; }
      }
        .em-process { fill: #c9d1d9; }
      }
    </style>
    <marker id="arrowhead-em" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#d1d5db"/>
    </marker>
  </defs>

  <!-- Model 1 -->
  <rect x="20" y="30" width="90" height="60" rx="6" fill="#f0fdf4" stroke="#10b981" stroke-width="1.5"/>
  <text x="65" y="50" text-anchor="middle" class="em-label">Model 1</text>
  <rect x="30" y="60" width="70" height="24" rx="4" fill="#10b981"/>
  <text x="65" y="77" text-anchor="middle" class="em-value">0.6</text>

  <!-- Model 2 -->
  <rect x="20" y="110" width="90" height="60" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.5"/>
  <text x="65" y="130" text-anchor="middle" class="em-label">Model 2</text>
  <rect x="30" y="140" width="70" height="24" rx="4" fill="#f59e0b"/>
  <text x="65" y="157" text-anchor="middle" class="em-value">0.8</text>

  <!-- Model 3 -->
  <rect x="130" y="70" width="90" height="60" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="175" y="90" text-anchor="middle" class="em-label">Model 3</text>
  <rect x="140" y="100" width="70" height="24" rx="4" fill="#8b5cf6"/>
  <text x="175" y="117" text-anchor="middle" class="em-value">0.7</text>

  <!-- Arrows to aggregation -->
  <path d="M 110 60 L 240 80" class="em-arrow" marker-end="url(#arrowhead-em)"/>
  <path d="M 110 140 L 240 120" class="em-arrow" marker-end="url(#arrowhead-em)"/>
  <path d="M 220 100 L 240 100" class="em-arrow" marker-end="url(#arrowhead-em)"/>

  <!-- Aggregation box -->
  <rect x="240" y="70" width="130" height="60" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
  <text x="305" y="90" text-anchor="middle" class="em-label">Vote / Average</text>
  <text x="305" y="115" text-anchor="middle" class="em-process" font-size="11">(0.6 + 0.8 + 0.7) / 3</text>

  <!-- Arrow to final prediction -->
  <path d="M 370 100 L 440 100" class="em-arrow" marker-end="url(#arrowhead-em)"/>

  <!-- Final prediction — height increased to 80 so value pill fits inside -->
  <rect x="440" y="70" width="100" height="80" rx="6" fill="#f0fdf4" stroke="#10b981" stroke-width="2"/>
  <text x="490" y="90" text-anchor="middle" class="em-label">Final</text>
  <text x="490" y="110" text-anchor="middle" class="em-label">Prediction</text>
  <!-- Value pill moved to y=120 (inside box bottom=150) -->
  <rect x="455" y="120" width="70" height="24" rx="4" fill="#10b981"/>
  <text x="490" y="137" text-anchor="middle" class="em-value">0.70</text>

</svg>
<div class="diagram-caption">Figure: Figure: Ensemble Methods - Combining Weak Learners</div>
</div>

Ensemble methods are the most powerful algorithms for **tabular data** (spreadsheets, databases). XGBoost and LightGBM dominate Kaggle competitions and are the go-to choice for most real-world business problems.

**The Two Ensemble Strategies:**

**Bagging (Random Forests):** Train many decision trees in parallel, each on a random subset of data and features. Take a majority vote (classification) or average (regression). Each tree sees different data, so they make **different errors**. Averaging cancels out individual mistakes.

**Boosting (XGBoost, LightGBM):** Train trees sequentially. Each new tree focuses specifically on the examples the previous trees got wrong. Tree 1 makes predictions → Tree 2 learns from Tree 1's errors → Tree 3 learns from remaining errors → ... The ensemble gradually zeroes in on the hard cases.

**Math Connection (ML2 — Algebra & Functions):**

**Variance reduction through averaging:** If a single model has prediction variance σ², and you average n independent models, the ensemble variance is σ²/n. With 100 trees: variance is reduced to 1% of a single tree's variance.

*Worked example:* Three models predict house prices for the same house:
- Model A: $280K (overestimates by $30K)
- Model B: $235K (underestimates by $15K)
- Model C: $260K (overestimates by $10K)
- Ensemble average: ($280K + $235K + $260K) / 3 = **$258K** (overestimates by only $8K)

The average error is smaller than any individual model's error!

**Math Connection (ML3 — Advanced):**

**Boosting as gradient descent in function space:** In normal gradient descent, you update weights. In boosting, you add a new tree. Each tree is trained on the **residuals** (errors) of the current ensemble:

Step 1: Tree₁ predicts. Residuals = actual - Tree₁_predictions
Step 2: Tree₂ is trained on residuals. New prediction = Tree₁ + α×Tree₂
Step 3: New residuals = actual - (Tree₁ + α×Tree₂). Tree₃ trains on these.

The parameter α (learning rate) controls how much each tree contributes. Small α = slower but more stable learning.

**Bagging reduces variance; Boosting reduces bias.** This is the fundamental distinction — they attack different sides of the bias-variance tradeoff.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_classification

# Generate a classification problem
X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                          n_redundant=2, random_state=42)

# Compare: single tree vs random forest vs gradient boosting
models = {
    "Single Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting (100 trees)": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

print("=== Ensemble Comparison (5-fold CV) ===")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"  {name:35s}: {scores.mean():.3f} ± {scores.std():.3f}")

# Feature importance from Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)
importances = rf.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

print(f"\nFeature Importance (Random Forest):")
for i in sorted_idx[:5]:
    bar = "█" * int(importances[i] * 50)
    print(f"  Feature {i}: {importances[i]:.3f} {bar}")

# Boosting: watch the error decrease as trees are added
print(f"\nBoosting: error vs number of trees:")
for n_trees in [1, 5, 10, 50, 100]:
    gb = GradientBoostingClassifier(n_estimators=n_trees, random_state=42)
    score = np.mean(cross_val_score(gb, X, y, cv=3))
    print(f"  {n_trees:3d} trees → accuracy = {score:.3f}")
```

**Week 13 Project:** Classical ML showdown:
1. Take a classification problem from your domain
2. Build and compare: decision tree, logistic regression, random forest, XGBoost
3. For each model: tune hyperparameters using grid search + cross-validation
4. Create a comparison table: accuracy, precision, recall, F1, training time
5. Visualize a decision tree from your forest — can you explain its logic to a non-technical person?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Random Forests — StatQuest | Video (10 min) | https://www.youtube.com/watch?v=J4Wdy0Wc_xQ |
| XGBoost — StatQuest | Video (25 min) | https://www.youtube.com/watch?v=OtD8wVaFm6E |
| AdaBoost — StatQuest | Video (20 min) | https://www.youtube.com/watch?v=LsK-xG1cLYA |
| XGBoost Documentation | Open source tool | https://xgboost.readthedocs.io |
| Ensemble Methods — scikit-learn | Documentation | https://scikit-learn.org/stable/modules/ensemble.html |
| Kaggle — Intro to XGBoost | Tutorial | https://www.kaggle.com/learn/intermediate-machine-learning |

---

