## Week 12: Feature Engineering & Model Selection

### Lesson 33: Feature Engineering — The Art of Representation

The single most impactful thing you can do to improve a model is usually **not** choosing a fancier algorithm — it's giving the model **better features**. Feature engineering is the art of transforming raw data into representations that make patterns easier for the model to find.

A raw "date" column (2024-03-15) is nearly useless to a model. But extract **day-of-week** (Friday), **month** (March), **is-weekend** (no), and **days-until-holiday** (17) — and suddenly the model can learn that sales spike on Fridays and before holidays.

**Key Feature Engineering Techniques:**

**One-hot encoding** converts categories into numbers. "Color: red/blue/green" becomes three binary columns:
- red = [1, 0, 0], blue = [0, 1, 0], green = [0, 0, 1]

Why not just use 1, 2, 3? Because that implies an order (green > blue > red) that doesn't exist.

**Feature scaling** ensures no feature dominates just because of its range. Two approaches:
- **Min-max normalization**: x_new = (x - min) / (max - min) → maps to [0, 1]
- **Z-score standardization**: x_new = (x - μ) / σ → centers at 0, scales by spread

**Feature interactions** create new features from combinations: height × width = area might be far more predictive of house price than either alone.

**Math Connection (ML2 — Algebra & Functions):**

*Worked example — one-hot encoding as vectors:*

Each category becomes a **unit vector** pointing in a unique, perpendicular direction in space. This means "red" and "blue" are equidistant from each other — exactly what we want (no category is "closer" to another).

The distance from red [1,0,0] to blue [0,1,0]:
d = √((1-0)² + (0-1)² + (0-0)²) = √2 ≈ 1.41

The distance from red to green [0,0,1]:
d = √((1-0)² + (0-0)² + (0-1)²) = √2 ≈ 1.41

Equal distances — exactly right. No color is "closer" to any other.

**Math Connection (ML3 — Advanced):**

**Polynomial features** let a linear model learn curves. From feature x, create x², x³, x×y. A linear model with polynomial features is still linear *in its parameters* (it learns weights for x, x², x³...) but can fit nonlinear relationships. This connects to **Taylor series** — any smooth function can be approximated by polynomials.

```python
import numpy as np

# Feature engineering in action
# Raw data: dates and a single feature
dates = ['2024-01-15', '2024-03-22', '2024-07-04', '2024-12-25']
prices = [100, 120, 200, 350]

# Extract features from dates
import datetime
for date_str, price in zip(dates, prices):
    date = datetime.datetime.strptime(date_str, '%Y-%m-%d')
    features = {
        'month': date.month,
        'day_of_week': date.weekday(),  # 0=Monday, 6=Sunday
        'is_weekend': 1 if date.weekday() >= 5 else 0,
        'quarter': (date.month - 1) // 3 + 1,
    }
    print(f"  {date_str} → {features} | price=${price}")

# One-hot encoding
colors = ['red', 'blue', 'green', 'red', 'blue']
unique_colors = sorted(set(colors))
one_hot = np.zeros((len(colors), len(unique_colors)))
for i, color in enumerate(colors):
    j = unique_colors.index(color)
    one_hot[i, j] = 1

print(f"\nOne-hot encoding:")
print(f"  Categories: {unique_colors}")
for color, vec in zip(colors, one_hot):
    print(f"  {color:5s} → {vec.astype(int)}")

# Feature scaling comparison
raw_data = np.array([150, 160, 170, 180, 250])

# Min-max: maps to [0, 1]
min_max = (raw_data - raw_data.min()) / (raw_data.max() - raw_data.min())

# Z-score: centers at 0, scales by std
z_score = (raw_data - np.mean(raw_data)) / np.std(raw_data)

print(f"\nRaw:     {raw_data}")
print(f"Min-max: {np.round(min_max, 3)}")
print(f"Z-score: {np.round(z_score, 3)}")

# Polynomial features: let linear model learn curves
from sklearn.preprocessing import PolynomialFeatures
X = np.array([[2], [3], [4], [5]])
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)
print(f"\nPolynomial features (degree 3):")
print(f"  Original: {X.flatten()} → Features: x, x², x³")
print(f"  {X_poly}")
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Feature Engineering — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/feature-engineering |
| Feature Engineering — Google ML Crash Course | Free course | https://developers.google.com/machine-learning/crash-course/numerical-data |
| One-Hot Encoding Explained — StatQuest | Video (5 min) | https://www.youtube.com/watch?v=589nCGeWG1w |
| Normalization vs Standardization — Analytics Vidhya | Article | https://www.analyticsvidhya.com/blog/2020/04/feature-scaling-machine-learning-normalization-standardization |
| scikit-learn Preprocessing | Documentation | https://scikit-learn.org/stable/modules/preprocessing.html |

---

### Lesson 34: Clustering & PCA — Finding Structure Without Labels

So far, all our ML has been **supervised** — we gave the model labeled examples ("this is spam", "this is not spam") and it learned to predict labels. But what if you have data with **no labels**? What if you want to discover hidden groups in your customer base, or reduce a 100-feature dataset to something you can visualize?


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 280" xmlns="http://www.w3.org/2000/svg" style="max-width: 560px;">
  <defs>
    <style>
      .cl-text { font-family: Inter, sans-serif; font-size: 13px; fill: #1f2937; }
      .cl-label { font-family: Inter, sans-serif; font-size: 12px; fill: #64748b; }
      .cl-value { font-family: "JetBrains Mono", monospace; font-size: 11px; fill: #64748b; }
      .cl-arrow { stroke: #d1d5db; stroke-width: 1.5; fill: none; }
      @media (prefers-color-scheme: dark) {
        .cl-text { fill: #c9d1d9; }
        .cl-label { fill: #8b949e; }
        .cl-value { fill: #8b949e; }
      }
    </style>
  </defs>

  <!-- Left side: Original features -->
  <rect x="20" y="20" width="200" height="240" fill="#eff6ff" stroke="#3b82f6" stroke-width="1" rx="4"/>
  <text x="120" y="45" text-anchor="middle" class="cl-text" font-weight="600">Original Features</text>

  <!-- Cluster 1 (Blue) -->
  <circle cx="70" cy="90" r="4" fill="#3b82f6"/>
  <circle cx="85" cy="100" r="4" fill="#3b82f6"/>
  <circle cx="75" cy="110" r="4" fill="#3b82f6"/>
  <circle cx="90" cy="95" r="4" fill="#3b82f6"/>
  <circle cx="80" cy="120" r="4" fill="#3b82f6"/>

  <!-- Cluster 2 (Green) -->
  <circle cx="140" cy="85" r="4" fill="#10b981"/>
  <circle cx="160" cy="95" r="4" fill="#10b981"/>
  <circle cx="155" cy="110" r="4" fill="#10b981"/>
  <circle cx="145" cy="120" r="4" fill="#10b981"/>
  <circle cx="170" cy="105" r="4" fill="#10b981"/>

  <!-- Cluster 3 (Purple) -->
  <circle cx="85" cy="180" r="4" fill="#8b5cf6"/>
  <circle cx="100" cy="170" r="4" fill="#8b5cf6"/>
  <circle cx="110" cy="185" r="4" fill="#8b5cf6"/>
  <circle cx="95" cy="195" r="4" fill="#8b5cf6"/>
  <circle cx="75" cy="190" r="4" fill="#8b5cf6"/>

  <!-- Axes labels -->
  <text x="50" y="245" class="cl-label">Feature 1</text>
  <text x="145" y="245" class="cl-label">Feature 2</text>

  <!-- Arrow -->
  <path d="M 230 160 L 300 160" class="cl-arrow" marker-end="url(#arrowhead)"/>
  <text x="265" y="150" text-anchor="middle" class="cl-label" font-size="11">PCA</text>

  <!-- Right side: Principal Components -->
  <rect x="340" y="20" width="200" height="240" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1" rx="4"/>
  <text x="440" y="45" text-anchor="middle" class="cl-text" font-weight="600">Principal Components</text>

  <!-- Projected points -->
  <circle cx="390" cy="110" r="4" fill="#3b82f6"/>
  <circle cx="405" cy="120" r="4" fill="#3b82f6"/>
  <circle cx="395" cy="130" r="4" fill="#3b82f6"/>
  <circle cx="410" cy="115" r="4" fill="#3b82f6"/>
  <circle cx="400" cy="140" r="4" fill="#3b82f6"/>

  <circle cx="460" cy="100" r="4" fill="#10b981"/>
  <circle cx="480" cy="110" r="4" fill="#10b981"/>
  <circle cx="475" cy="125" r="4" fill="#10b981"/>
  <circle cx="465" cy="135" r="4" fill="#10b981"/>
  <circle cx="490" cy="120" r="4" fill="#10b981"/>

  <circle cx="405" cy="200" r="4" fill="#8b5cf6"/>
  <circle cx="420" cy="190" r="4" fill="#8b5cf6"/>
  <circle cx="430" cy="205" r="4" fill="#8b5cf6"/>
  <circle cx="415" cy="215" r="4" fill="#8b5cf6"/>
  <circle cx="395" cy="210" r="4" fill="#8b5cf6"/>

  <!-- Axes -->
  <line x1="360" y1="160" x2="420" y2="160" stroke="#8b5cf6" stroke-width="1.5"/>
  <polygon points="420,160 415,157 415,163" fill="#8b5cf6"/>
  <text x="430" y="165" class="cl-label">PC1</text>

  <line x1="390" y1="180" x2="390" y2="120" stroke="#8b5cf6" stroke-width="1.5"/>
  <polygon points="390,120 387,125 393,125" fill="#8b5cf6"/>
  <text x="355" y="110" class="cl-label">PC2</text>

  <defs>
    <marker id="arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#d1d5db"/>
    </marker>
  </defs>
</svg>
<div class="diagram-caption">Figure: Figure: Original Features → Principal Components</div>
</div>

This is **unsupervised learning**, and the two most important techniques are **k-Means clustering** (finding groups) and **PCA** (reducing dimensions).

**k-Means Clustering — How It Works:**

1. Choose k (the number of clusters you want)
2. Randomly place k "centroids" (cluster centers) in the feature space
3. **Assign** each data point to its nearest centroid
4. **Update** each centroid to the mean position of all points assigned to it
5. Repeat steps 3-4 until centroids stop moving (convergence)

The algorithm discovers natural groupings in data that you didn't know existed. Feed it customer purchase data with no labels, and it might discover "budget shoppers," "luxury buyers," and "seasonal spenders" — segments that can drive business strategy.

**PCA — Dimensionality Reduction:**

If you have 100 features, you can't visualize the data (humans max out at 3D). PCA finds the directions in which the data varies most and projects it onto those directions. If 95% of the variation is captured by just 3 directions, you can reduce from 100 features to 3 and lose almost nothing.

**Math Connection (ML2 — Algebra & Functions):**

**k-Means is iterative averaging.** The centroid of a cluster is the mean of all its points:

centroid_x = Σxᵢ / n,  centroid_y = Σyᵢ / n

*Worked example:* Cluster A has points (1,2), (3,4), (2,3). Centroid = ((1+3+2)/3, (2+4+3)/3) = (2, 3).

**Math Connection (ML3 — Advanced):**

PCA uses **eigenvectors** of the data's covariance matrix. The eigenvectors point in the directions of maximum variance, and the eigenvalues tell you how much variance each direction captures.

Think of it as rotating your coordinate system to align with the data's natural shape. If your data forms an elongated ellipse, the first principal component points along the long axis (most variance), and the second along the short axis (less variance).

```python
import numpy as np

# k-Means from scratch
def kmeans(X, k, max_iters=100):
    """Simple k-Means clustering."""
    n = len(X)
    # Step 1: Random initialization
    centroids = X[np.random.choice(n, k, replace=False)]
    
    for iteration in range(max_iters):
        # Step 2: Assign each point to nearest centroid
        distances = np.array([np.sqrt(np.sum((X - c)**2, axis=1)) for c in centroids])
        labels = np.argmin(distances, axis=0)
        
        # Step 3: Update centroids to mean of assigned points
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        # Check convergence
        if np.allclose(centroids, new_centroids):
            print(f"  Converged after {iteration + 1} iterations")
            break
        centroids = new_centroids
    
    return labels, centroids

# Generate sample data: 3 natural clusters
np.random.seed(42)
cluster1 = np.random.randn(30, 2) + [0, 0]    # centered at (0,0)
cluster2 = np.random.randn(30, 2) + [5, 5]    # centered at (5,5)
cluster3 = np.random.randn(30, 2) + [10, 0]   # centered at (10,0)
X = np.vstack([cluster1, cluster2, cluster3])

labels, centroids = kmeans(X, k=3)
print(f"Cluster sizes: {[np.sum(labels==i) for i in range(3)]}")
print(f"Centroids:\n{np.round(centroids, 2)}")

# PCA from scratch
print("\n=== PCA ===")
# High-dimensional data: 5 features, but really only 2 matter
np.random.seed(42)
n_samples = 100
# True dimensions
z1 = np.random.randn(n_samples)
z2 = np.random.randn(n_samples)
# 5 features are all combinations of these 2 + noise
X_high = np.column_stack([
    3*z1 + 0.1*np.random.randn(n_samples),
    2*z2 + 0.1*np.random.randn(n_samples),
    z1 + z2 + 0.1*np.random.randn(n_samples),
    -z1 + 2*z2 + 0.1*np.random.randn(n_samples),
    2*z1 - z2 + 0.1*np.random.randn(n_samples),
])

# Center the data
X_centered = X_high - np.mean(X_high, axis=0)

# Covariance matrix
cov_matrix = np.cov(X_centered.T)

# Eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort by eigenvalue (largest first)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# How much variance does each component explain?
total_variance = np.sum(eigenvalues)
for i, ev in enumerate(eigenvalues):
    pct = ev / total_variance * 100
    cumulative = np.sum(eigenvalues[:i+1]) / total_variance * 100
    print(f"  PC{i+1}: {pct:.1f}% variance (cumulative: {cumulative:.1f}%)")

# Result: first 2 components capture ~95%+ of variance
# We can reduce from 5 dimensions to 2 with almost no information loss!
```

**Choosing k — the elbow method:** Plot the total within-cluster distance for k=1,2,3,...,10. The plot typically forms an "elbow" shape — the point where adding more clusters gives diminishing returns is your best k.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| k-Means Clustering — StatQuest | Video (9 min) | https://www.youtube.com/watch?v=4b5d3muPQmA |
| PCA — StatQuest (Main Ideas) | Video (20 min) | https://www.youtube.com/watch?v=FgakZw6K1QQ |
| Visualizing k-Means — Naftali Harris | Interactive | https://www.naftaliharris.com/blog/visualizing-k-means-clustering |
| PCA Explained — setosa.io | Interactive visual | https://setosa.io/ev/principal-component-analysis |
| Unsupervised Learning — Google ML Course | Free course | https://developers.google.com/machine-learning/clustering |
| Eigenvectors — 3Blue1Brown | Video (17 min) | https://www.youtube.com/watch?v=PFDu9oVAE1g |

---

### Lesson 35: Model Selection & Regularization

With dozens of algorithms and each having multiple hyperparameters, how do you find the best combination? You do it **systematically**, not by guessing. This lesson teaches the professional workflow: define a search space, use cross-validation to evaluate honestly, and apply regularization to prevent overfitting.

**Grid Search:** Define a grid of hyperparameters to try:
- k-NN: k = [1, 3, 5, 7, 9, 11]
- Ridge regression: λ = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
- Train and evaluate a model for every combination. Pick the one with the best cross-validation score.

**Cross-Validation Revisited:** A single train/test split can be lucky. **k-fold cross-validation** (typically k=5) splits data into 5 parts, trains 5 times (each time holding out a different part), and averages the results. This gives a much more reliable performance estimate.

**Regularization in Practice:**

The regularized loss function adds a penalty for complexity:

Loss_total = Loss_data + λ × Penalty

- **Ridge (L2)**: Penalty = Σwᵢ². Penalizes large weights quadratically. Weights shrink toward zero but never reach it.
- **Lasso (L1)**: Penalty = Σ|wᵢ|. Pushes some weights to **exactly zero** — automatic feature selection!
- **ElasticNet**: combines both: α × L1 + (1-α) × L2. Gets the best of both.

**Math Connection (ML3 — Advanced):**

**The geometry of regularization** explains why L1 and L2 behave differently:

In 2D (two weights w₁, w₂), the data loss wants weights at some optimal point. Regularization constrains weights to a region:
- **L2** constrains to a **circle**: w₁² + w₂² ≤ r². The optimal point on the circle boundary is rarely at an axis — so weights get small but not zero.
- **L1** constrains to a **diamond**: |w₁| + |w₂| ≤ r. The diamond has corners on the axes. The optimal point often lands at a corner — meaning one weight is exactly zero. This is why L1 does feature selection.

*Worked example — hyperparameter tuning:*

You're optimizing at **two levels simultaneously**:
- **Inner loop**: for a given λ, find the best weights by minimizing Loss_data + λ × Penalty
- **Outer loop**: try different λ values, pick the one with best cross-validation score

This is **nested optimization** — a concept you'll see again in architecture search and meta-learning.

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler

# Generate data with some irrelevant features
np.random.seed(42)
n = 200
# Only first 3 features matter, next 7 are noise
X_useful = np.random.randn(n, 3)
X_noise = np.random.randn(n, 7)
X = np.hstack([X_useful, X_noise])
y = 3*X[:,0] - 2*X[:,1] + 1.5*X[:,2] + np.random.randn(n) * 0.5

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compare Ridge (L2) vs Lasso (L1) at different λ values
print("=== Ridge (L2) vs Lasso (L1) ===")
print(f"{'λ':>8} | {'Ridge R²':>10} | {'Lasso R²':>10} | {'Lasso zeros':>12}")
print("-" * 50)

for alpha in [0.001, 0.01, 0.1, 1.0, 10.0]:
    ridge = Ridge(alpha=alpha)
    lasso = Lasso(alpha=alpha)
    
    ridge_score = np.mean(cross_val_score(ridge, X_scaled, y, cv=5))
    lasso_score = np.mean(cross_val_score(lasso, X_scaled, y, cv=5))
    
    lasso.fit(X_scaled, y)
    n_zeros = np.sum(np.abs(lasso.coef_) < 0.01)
    
    print(f"{alpha:>8.3f} | {ridge_score:>10.4f} | {lasso_score:>10.4f} | {n_zeros:>12d}/10")

# Lasso at the right λ zeros out the 7 noise features!

# Grid search: automated hyperparameter tuning
print("\n=== Grid Search with Cross-Validation ===")
param_grid = {'alpha': [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]}

for name, model in [("Ridge", Ridge()), ("Lasso", Lasso())]:
    grid = GridSearchCV(model, param_grid, cv=5, scoring='r2')
    grid.fit(X_scaled, y)
    print(f"{name}: best α={grid.best_params_['alpha']}, best R²={grid.best_score_:.4f}")
    
    # Show which features Lasso keeps
    if name == "Lasso":
        print(f"  Feature weights: {np.round(grid.best_estimator_.coef_, 3)}")
        print(f"  Features 0-2 (useful) have large weights, 3-9 (noise) are ~0")
```

**Week 12 Project:** Feature engineering + model selection challenge:
1. Take your domain dataset and engineer at least 10 new features
2. Apply PCA — how many components capture 95% of variance?
3. Run k-Means clustering — do the clusters make domain sense?
4. Compare 3+ models with proper cross-validation and regularization
5. Document: which features mattered most? Which model won and why?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Regularization — StatQuest (Ridge) | Video (21 min) | https://www.youtube.com/watch?v=Q81RR3Y5iRs |
| Regularization — StatQuest (Lasso) | Video (8 min) | https://www.youtube.com/watch?v=NGf0voTMlcs |
| Cross Validation — scikit-learn | Documentation | https://scikit-learn.org/stable/modules/cross_validation.html |
| Hyperparameter Tuning — Google ML Course | Free course | https://developers.google.com/machine-learning/crash-course |
| ElasticNet — StatQuest | Video (5 min) | https://www.youtube.com/watch?v=1dKRdX9bfIo |

---

