## Week 15: Time Series, Recommendation Systems & Practical Applications

### Lesson 42: Time Series Analysis & Forecasting

Time series data is everywhere: stock prices, temperature readings, website traffic, heart rate monitors. What makes it different from regular data is that **order matters** — shuffling the rows destroys the information. The value at time t is correlated with values at t-1, t-2, etc., and there are patterns (trends, seasons) that only exist across time.

**The Three Components of Time Series:**

Every time series can be decomposed into:
- **Trend**: the long-term direction (sales growing 5% per year)
- **Seasonality**: repeating patterns (ice cream sales peak in summer, dip in winter)
- **Noise (residual)**: random variation that can't be predicted

**Moving Averages — Smoothing the Noise:**

A moving average of window size n replaces each value with the average of itself and its neighbors. This filters out short-term noise to reveal the underlying pattern.

*Worked example — 3-day moving average:*

Daily temperatures: [72, 75, 68, 80, 74, 71, 78]

MA(3):
- Day 3: (72 + 75 + 68) / 3 = 71.7
- Day 4: (75 + 68 + 80) / 3 = 74.3
- Day 5: (68 + 80 + 74) / 3 = 74.0
- Day 6: (80 + 74 + 71) / 3 = 75.0
- Day 7: (74 + 71 + 78) / 3 = 74.3

The MA line is smoother — the spike on day 4 (80) is dampened.

**Math Connection (ML2 — Algebra & Functions):**

**Trend as slope:** Fit a line y = mt + b to time series data. Positive slope = growing, negative = declining. This is linear regression applied to time! The slope tells you the rate of change — exactly the concept from algebra.

**Seasonality as sine waves:** If sales peak every December, the pattern repeats every 12 months. This is periodic behavior described by sin(2πt/12). Trigonometry from math class directly models seasonal patterns.

**Math Connection (ML3 — Advanced):**

**Autocorrelation** measures how correlated today's value is with past values: ACF(k) = correlation(yₜ, yₜ₋ₖ). High autocorrelation at lag 7 means "today's value is similar to a week ago's" (weekly pattern). High at lag 365 means a yearly cycle.

**Stationarity:** Many models assume the mean and variance don't change over time. Real data often violates this (e.g., growing trend changes the mean). **Differencing** — computing yₜ - yₜ₋₁ — removes the trend and often makes data stationary.

```python
import numpy as np

# Generate synthetic time series: trend + seasonality + noise
np.random.seed(42)
days = 365
t = np.arange(days)

trend = 0.1 * t                           # growing 0.1 units per day
seasonality = 10 * np.sin(2 * np.pi * t / 365)  # yearly cycle
noise = np.random.normal(0, 2, days)
sales = 50 + trend + seasonality + noise   # combine all components

print("=== Time Series Decomposition ===")
print(f"Day   1: sales={sales[0]:.1f} (trend={trend[0]:.1f}, season={seasonality[0]:.1f})")
print(f"Day 180: sales={sales[180]:.1f} (trend={trend[180]:.1f}, season={seasonality[180]:.1f})")
print(f"Day 365: sales={sales[364]:.1f} (trend={trend[364]:.1f}, season={seasonality[364]:.1f})")

# Moving average
def moving_average(data, window):
    """Compute moving average with given window size."""
    ma = np.full(len(data), np.nan)
    for i in range(window - 1, len(data)):
        ma[i] = np.mean(data[i - window + 1:i + 1])
    return ma

ma_7 = moving_average(sales, 7)
ma_30 = moving_average(sales, 30)

print(f"\nMoving Averages at day 200:")
print(f"  Raw:    {sales[200]:.1f}")
print(f"  MA(7):  {ma_7[200]:.1f}  (smooths daily noise)")
print(f"  MA(30): {ma_30[200]:.1f} (reveals trend)")

# Autocorrelation: detect seasonality
def autocorrelation(data, lag):
    """Compute autocorrelation at given lag."""
    n = len(data)
    mean = np.mean(data)
    var = np.var(data)
    shifted = data[lag:] - mean
    original = data[:n-lag] - mean
    return np.mean(shifted * original) / var

print(f"\nAutocorrelation (detecting patterns):")
for lag in [1, 7, 30, 90, 182, 365]:
    ac = autocorrelation(sales, min(lag, days - 1))
    bar = "█" * int(abs(ac) * 20)
    print(f"  Lag {lag:3d} days: {ac:+.3f} {bar}")
# Expect high autocorrelation at lag ~365 (yearly cycle)
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Time Series — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/time-series |
| Time Series Analysis — StatQuest | Video playlist | https://www.youtube.com/playlist?list=PLblh5JKOoLUIxGDQs4LFFD--41Vzf-ME1 |
| ARIMA Explained — StatQuest | Video (17 min) | https://www.youtube.com/watch?v=Y2khrpVo6qI |
| Moving Averages — Khan Academy | Interactive | https://www.khanacademy.org/math/ap-statistics/bivariate-data-ap/smoothing-time-series/v/moving-average |
| Prophet (Meta) — Time Series Forecasting | Open source tool | https://facebook.github.io/prophet |

---

### Lesson 43: Recommendation Systems — How Netflix Knows What You'll Watch

When Netflix suggests "Because you watched Stranger Things," or TikTok serves you videos you can't stop watching, there's a recommendation algorithm behind it. These systems are arguably the most commercially impactful application of AI — they drive the majority of what people watch, buy, and read online.

**Two Fundamental Approaches:**

**Collaborative filtering:** "People who liked X also liked Y." You don't need to understand *what* a movie is about — just that User A and User B have similar taste. If A loved movies 1, 3, and 7, and B loved 1, 3, and 7 but also 9 — recommend movie 9 to A.

**Content-based filtering:** Recommend items similar to what you've liked, based on features. If you loved three sci-fi action movies with strong female leads, recommend another sci-fi action movie with a strong female lead.

**Hybrid systems** (used by Netflix, Spotify, YouTube) combine both approaches for better results.

**Math Connection (ML2 — Algebra & Functions):**

The **ratings matrix** is the core data structure. Rows = users, columns = items, values = ratings:

|  | Movie 1 | Movie 2 | Movie 3 | Movie 4 |
|---|---|---|---|---|
| User A | 5 | ? | 4 | ? |
| User B | 4 | 2 | 5 | ? |
| User C | ? | 5 | ? | 4 |

Most entries are **missing** (you haven't rated most movies). The entire goal is to **fill in the blanks** — predict what you'd rate movies you haven't seen, then recommend the highest predicted ratings.

**Similarity as distance:** Use cosine similarity between user rating vectors to find "taste neighbors." User A = [5, ?, 4, ?] and User B = [4, 2, 5, ?] have similar taste. User C = [?, 5, ?, 4] is quite different.

**Math Connection (ML3 — Advanced):**

**Matrix factorization** is the mathematical heart of recommendation systems. Decompose the ratings matrix R (m users × n items) into two smaller matrices:

R ≈ U × V, where U is m×k and V is k×n

The dimension k is small (e.g., 50). Each of these k dimensions represents a **latent feature** — perhaps "how much action," "how complex the plot is," or "mood darkness." These features are discovered automatically, not defined by humans.

This is the same **low-rank approximation** idea behind LoRA (Lesson 40) and PCA (Lesson 34).

```python
import numpy as np

# Simple collaborative filtering recommendation system
# Ratings matrix: users × movies (0 = not rated)
ratings = np.array([
    [5, 3, 0, 1, 4],   # User 0: likes action (movies 0,4), dislikes romance (movie 3)
    [4, 0, 0, 1, 5],   # User 1: similar taste to User 0
    [1, 1, 5, 4, 0],   # User 2: opposite taste — likes romance/drama
    [0, 3, 4, 5, 1],   # User 3: similar to User 2
    [5, 4, 1, 0, 4],   # User 4: similar to User 0
])
movie_names = ["Action Hero", "Thriller X", "Romance Y", "Drama Z", "Sci-Fi W"]

def cosine_sim(a, b):
    """Cosine similarity, ignoring zeros (unrated)."""
    mask = (a > 0) & (b > 0)  # Only compare movies both users rated
    if mask.sum() == 0:
        return 0
    a_masked, b_masked = a[mask], b[mask]
    dot = np.dot(a_masked, b_masked)
    return dot / (np.linalg.norm(a_masked) * np.linalg.norm(b_masked))

# Find similar users to User 0
target_user = 0
print(f"Finding users similar to User {target_user}:")
similarities = []
for i in range(len(ratings)):
    if i != target_user:
        sim = cosine_sim(ratings[target_user], ratings[i])
        similarities.append((i, sim))
        print(f"  User {i}: similarity = {sim:.3f}")

# Recommend: predict rating for unrated movies
print(f"\nUser {target_user}'s ratings: {ratings[target_user]}")
print(f"Unrated movies: {[movie_names[i] for i, r in enumerate(ratings[target_user]) if r == 0]}")

# Weighted average of similar users' ratings
similarities.sort(key=lambda x: x[1], reverse=True)
top_2_similar = similarities[:2]

for movie_idx in range(len(movie_names)):
    if ratings[target_user][movie_idx] == 0:  # Unrated
        weighted_sum = 0
        weight_total = 0
        for user_idx, sim in top_2_similar:
            if ratings[user_idx][movie_idx] > 0:
                weighted_sum += sim * ratings[user_idx][movie_idx]
                weight_total += abs(sim)
        if weight_total > 0:
            predicted = weighted_sum / weight_total
            print(f"  Predicted rating for '{movie_names[movie_idx]}': {predicted:.1f}")

# Matrix factorization (simplified)
# Decompose R ≈ U × V where R is 5×5, U is 5×2, V is 2×5
# k=2 latent features discovered automatically
print(f"\n=== Matrix Factorization (k=2 latent features) ===")
from numpy.linalg import svd
U, sigma, Vt = svd(ratings.astype(float), full_matrices=False)
k = 2
R_approx = U[:, :k] @ np.diag(sigma[:k]) @ Vt[:k, :]
print(f"Original ratings (User 0): {ratings[0]}")
print(f"Reconstructed (k={k}):     {np.round(R_approx[0], 1)}")
print(f"The reconstructed value for unrated movies = predicted rating!")
```

**Ethics note:** Recommendation systems optimize for **engagement** (clicks, watch time), not **well-being**. This creates filter bubbles and can maximize addictive behavior. As an AI builder, always ask: what am I optimizing for, and who benefits?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Recommendation Systems — Google ML Course | Free course | https://developers.google.com/machine-learning/recommendation |
| Collaborative Filtering — StatQuest | Video (13 min) | https://www.youtube.com/watch?v=ZspR5PZemcs |
| Building a Recommender — Kaggle | Tutorial notebook | https://www.kaggle.com/code |
| SVD Explained — Steve Brunton | Video (15 min) | https://www.youtube.com/watch?v=nbBvuuNVfco |
| The Social Dilemma — Discussion Guide | Supplementary | https://www.thesocialdilemma.com |
| Surprise Library (Python) | Open source tool | https://surpriselib.com |

---

### Lesson 44: Classifying Nonlinear Features — SVMs & Kernel Methods

Imagine data arranged in a circle surrounded by a ring — clearly two separate groups, but **no straight line can separate them**. What if you could lift the data into 3D by adding z = x² + y²? The circle (low z) and the ring (high z) become separable by a flat plane. This is the core insight of **kernel methods**: project data into higher dimensions where it becomes linearly separable.

**Support Vector Machines (SVMs)** find the hyperplane that separates classes with the **maximum margin** — the widest possible gap between the closest points of each class. These closest points are called **support vectors** (they "support" the boundary).

**The Kernel Trick:** Computing the actual high-dimensional transformation is expensive. The kernel trick avoids it: instead of transforming every point then computing dot products, it computes a **kernel function** K(x,y) that gives you the dot product in high-dimensional space directly. You never actually compute the transformation — mathematically equivalent, computationally cheaper.

**Math Connection (ML3 — Advanced):**

**Margin maximization** is a constrained optimization problem. The margin is the distance from the decision boundary to the nearest data point. SVM maximizes this margin because a wider margin means more confidence — new points far from the boundary are classified correctly even with noise.

**The RBF (Radial Basis Function) kernel:**

K(x, y) = e^(-γ ||x - y||²)

This maps data to **infinite** dimensions! When two points are close (small distance), K ≈ 1. When far apart, K ≈ 0. The parameter γ controls sensitivity: large γ = only very close points matter (complex boundary), small γ = distant points influence (simpler boundary).

*Worked example:*

Two points: a = [1, 2] and b = [3, 4]. With γ = 0.5:
- ||a - b||² = (1-3)² + (2-4)² = 4 + 4 = 8
- K(a, b) = e^(-0.5 × 8) = e^(-4) ≈ 0.018 — these points are "far apart" in kernel space

With c = [1.1, 2.1]:
- ||a - c||² = 0.01 + 0.01 = 0.02
- K(a, c) = e^(-0.5 × 0.02) = e^(-0.01) ≈ 0.99 — these points are "nearly identical"

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_circles
from sklearn.model_selection import cross_val_score

# Generate nonlinear data: inner circle vs outer ring
X, y = make_circles(n_samples=200, noise=0.1, factor=0.3, random_state=42)

print("=== Linear vs Nonlinear SVM ===")
# Linear SVM — can't separate circles
linear_svm = SVC(kernel='linear')
linear_score = np.mean(cross_val_score(linear_svm, X, y, cv=5))
print(f"Linear SVM accuracy: {linear_score:.1%} (can't separate circles with a line!)")

# RBF kernel SVM — projects to higher dimension
rbf_svm = SVC(kernel='rbf', gamma=1.0)
rbf_score = np.mean(cross_val_score(rbf_svm, X, y, cv=5))
print(f"RBF SVM accuracy:    {rbf_score:.1%} (kernel trick works!)")

# Why it works: add z = x² + y² dimension
z = X[:, 0]**2 + X[:, 1]**2
print(f"\nAdding z = x² + y²:")
print(f"  Inner circle z: mean={z[y==1].mean():.2f} (low)")
print(f"  Outer ring z:   mean={z[y==0].mean():.2f} (high)")
print(f"  Now separable by z ≈ {np.mean(z):.2f}!")

# RBF kernel computation
def rbf_kernel(x1, x2, gamma=0.5):
    """RBF kernel: similarity based on distance."""
    dist_sq = np.sum((x1 - x2) ** 2)
    return np.exp(-gamma * dist_sq)

# Show kernel values between sample points
a = X[0]  # An inner circle point
for i in [0, 1, 100, 101]:  # Compare with nearby and far points
    k = rbf_kernel(a, X[i])
    same_class = "same" if y[0] == y[i] else "diff"
    dist = np.sqrt(np.sum((a - X[i])**2))
    print(f"  K(point_0, point_{i}): {k:.4f} (dist={dist:.2f}, class={same_class})")
# Points in same class → high kernel value (similar)
# Points in different class → low kernel value (dissimilar)

# The γ parameter controls complexity
print(f"\n=== Effect of gamma on SVM ===")
for gamma in [0.1, 1.0, 10.0, 100.0]:
    svm = SVC(kernel='rbf', gamma=gamma)
    score = np.mean(cross_val_score(svm, X, y, cv=5))
    print(f"  gamma={gamma:5.1f}: accuracy={score:.1%} "
          f"{'← too simple' if score < 0.9 else '← good' if gamma <= 10 else '← overfitting risk'}")
```

**Week 15 Project:** Applied ML techniques:
1. **Time series**: find time series data in your domain, decompose it, and forecast. Evaluate using RMSE on a held-out future period.
2. **Recommendation or SVM**: build a recommendation system OR apply SVM/kernel methods to a nonlinear classification problem.
3. Present: what technique did you use, why, and how does it connect to the math?

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| SVM — StatQuest | Video (21 min) | https://www.youtube.com/watch?v=efR1C6CvhmE |
| Kernel Trick — StatQuest | Video (5 min) | https://www.youtube.com/watch?v=Q7vT0--5VII |
| SVM Visual Explanation — MIT | Interactive | https://web.mit.edu/6.034/wwwbob/svm-notes-long-08.pdf |
| scikit-learn SVM Guide | Documentation | https://scikit-learn.org/stable/modules/svm.html |
| Kernel Methods — Google ML Course | Free module | https://developers.google.com/machine-learning/crash-course |

---

