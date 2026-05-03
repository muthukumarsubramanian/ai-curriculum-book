## Week 8–9: Domain AI & Building Prototypes

### Lesson 22: AI Across Domains — Pick Your Battlefield

AI isn't one thing — it's a toolbox, and different fields use different tools in different ways. A doctor using AI to detect skin cancer faces completely different challenges than a musician using AI to generate beats, even though the underlying math (neural networks, training loops, loss functions) is similar. This lesson surveys how AI is applied across major domains so you can **choose a field that excites you** for your build project.

**AI in Key Domains:**

**Healthcare:** AI classifies skin lesions from photos (dermatology), detects pneumonia in chest X-rays (radiology), summarizes clinical notes, and predicts patient readmission risk. The critical challenge: **false negatives can be deadly**. Missing a cancer diagnosis is far worse than flagging a healthy patient for additional testing.

**Climate & Environment:** Wildfire prediction from satellite imagery, carbon emissions tracking, extreme weather forecasting, and ocean ecosystem monitoring. Models must handle massive spatial-temporal datasets and often work with sparse sensor data.

**Finance:** Fraud detection (is this credit card transaction suspicious?), credit scoring (should this person get a loan?), algorithmic trading, and anti-money laundering. Speed matters — a fraud model must decide in milliseconds.

**Education:** Personalized tutoring systems that adapt to each student's pace, automated essay grading, accessibility tools for students with disabilities, and dropout prediction to enable early intervention.

**Creative Arts:** Music generation, style transfer in images, game AI that adapts to player skill, screenwriting assistance, and architectural design optimization.

**Agriculture:** Crop disease detection from drone imagery, yield prediction from weather + soil data, irrigation optimization, and livestock health monitoring.

**Math Connection (ML2 — Algebra & Functions):**

Different domains need different **error metrics** because the *cost* of mistakes varies:

*Worked example — asymmetric costs:*

In cancer screening:
- **False positive** (healthy patient flagged): unnecessary biopsy. Cost: ~$1,000 + anxiety
- **False negative** (cancer missed): delayed treatment. Cost: potentially fatal

These aren't equal! We can formalize this with **cost-sensitive evaluation**:

Total cost = (Cost_FN × number of false negatives) + (Cost_FP × number of false positives)

If a false negative costs 100× more than a false positive:
Total cost = 100 × FN + 1 × FP

A model with 5 false negatives and 50 false positives: cost = 100×5 + 1×50 = **550**
A model with 1 false negative and 200 false positives: cost = 100×1 + 1×200 = **300** ← better!

The second model is more cautious (more false alarms) but catches more cancer cases.

```python
# Comparing models with asymmetric costs
def evaluate_model(fn, fp, cost_fn=100, cost_fp=1):
    """Calculate total cost with asymmetric error costs."""
    total_cost = cost_fn * fn + cost_fp * fp
    return total_cost

# Cancer screening: two different models
models = {
    "Model A (balanced)":    {"fn": 5, "fp": 50},
    "Model B (cautious)":    {"fn": 1, "fp": 200},
    "Model C (aggressive)":  {"fn": 10, "fp": 10},
}

print("Cancer Screening Evaluation (FN cost=100, FP cost=1):")
print("-" * 55)
for name, errors in models.items():
    cost = evaluate_model(errors["fn"], errors["fp"])
    print(f"  {name}: FN={errors['fn']}, FP={errors['fp']} → Cost={cost}")

# Model B wins — it catches the most cancer cases
# even though it has the most false alarms

# Different domain, different costs!
print("\nSpam Filter (FN cost=1, FP cost=10):")
print("(Missing spam is annoying; deleting real email is worse)")
print("-" * 55)
for name, errors in models.items():
    cost = evaluate_model(errors["fn"], errors["fp"], cost_fn=1, cost_fp=10)
    print(f"  {name}: FN={errors['fn']}, FP={errors['fp']} → Cost={cost}")
# Now Model C wins — it has the fewest false positives (deleted real emails)
```

**Key insight:** The same model can be "best" in one domain and "worst" in another. The math is identical — only the costs change. Always ask: **"What's the cost of being wrong in each direction?"**

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Papers With Code — State of the Art | Research tracker | https://paperswithcode.com |
| Semantic Scholar | Paper search | https://www.semanticscholar.org |
| Google Scholar | Paper search | https://scholar.google.com |
| AI in Healthcare — Coursera (audit free) | Video course | https://www.coursera.org/specializations/ai-healthcare |
| Climate Change AI | Research community | https://www.climatechange.ai |
| Kaggle Competitions — Browse by Domain | Datasets + challenges | https://www.kaggle.com/competitions |

---

### Lesson 23: Data Collection & Quality

"Garbage in, garbage out" is the oldest rule in computing, and it's especially true for AI. A state-of-the-art neural network trained on dirty data will produce terrible results, while a simple algorithm trained on clean, well-curated data can outperform it. Data scientists spend **60-80% of their time** cleaning and preparing data — it's the most important and least glamorous part of the job.

**The most common data problems:**

**Missing values:** Real datasets almost always have gaps. A patient skipped a question on a form, a sensor went offline, a web scraper hit a timeout. You have three options:
1. **Drop the row** — simple but wasteful, especially if only one column is missing
2. **Fill with a statistic** (mean, median, mode) — quick but assumes the missing data is random
3. **Predict the missing value** from other columns — more accurate but more complex

**Outliers:** A value of 900 in an "age" column is clearly an error. But what about 115? That *could* be a data entry error or a genuine supercentenarian. You need domain knowledge to decide.

**Inconsistency:** "USA", "United States", "US", "U.S.A." are all the same country but look like four different values to a computer.

**Math Connection (ML2 — Algebra & Functions):**

**Imputation** (filling missing values) is applied statistics:

*Worked example:* House prices dataset with missing values in the "lot_size" column.

Lot sizes: [5000, 6200, ?, 8500, 7100, ?, 5800, 9200, 6800, ?]

- **Mean imputation**: mean of known values = (5000+6200+8500+7100+5800+9200+6800)/7 = 6943. Fill all missing with 6943.
- **Median imputation**: sorted known = [5000, 5800, 6200, 6800, 7100, 8500, 9200]. Median = 6800. Better if the distribution is skewed.

**IQR method for outlier detection:**
- Q1 (25th percentile) = 5800
- Q3 (75th percentile) = 8500
- IQR = Q3 - Q1 = 2700
- Lower fence = Q1 - 1.5 × IQR = 5800 - 4050 = 1750
- Upper fence = Q3 + 1.5 × IQR = 8500 + 4050 = 12550
- Anything below 1750 or above 12550 is an outlier

**Math Connection (ML3 — Advanced):**

**Sampling bias** occurs when your data doesn't represent the population you care about. If a facial recognition system is trained mostly on light-skinned faces, it will perform poorly on darker skin tones — not because the algorithm is biased, but because the *data* is biased. This is **selection bias** in statistical terms.

**Class imbalance** is a mathematical challenge: if 95% of credit card transactions are legitimate and 5% are fraud, a model that always says "legitimate" gets 95% accuracy but catches zero fraud. Solutions include oversampling the minority class, undersampling the majority, or generating synthetic examples (SMOTE).

```python
import numpy as np

# Data cleaning in action
data = {
    'age': [25, 30, 22, 999, 45, 28, 33, -5, 40, 35],
    'income': [50000, 65000, None, 80000, None, 55000, 72000, 48000, None, 60000],
    'city': ['New York', 'NYC', 'new york', 'Boston', 'boston', 'Boston', 'NYC', 'New York', 'Boston', 'NYC']
}

ages = np.array(data['age'])
incomes = np.array([x if x is not None else np.nan for x in data['income']], dtype=float)

# Step 1: Fix outliers in age (valid range: 0-120)
print("Ages before cleaning:", ages)
valid_mask = (ages >= 0) & (ages <= 120)
ages_clean = np.where(valid_mask, ages, np.nan)
print("Ages after cleaning:", ages_clean)

# Step 2: Impute missing incomes
known_incomes = incomes[~np.isnan(incomes)]
mean_income = np.nanmean(incomes)
median_income = np.nanmedian(incomes)
print(f"\nKnown incomes: {known_incomes}")
print(f"Mean: ${mean_income:,.0f}, Median: ${median_income:,.0f}")

# Fill missing with median (more robust to outliers)
incomes_filled = np.where(np.isnan(incomes), median_income, incomes)
print(f"Incomes after imputation: {incomes_filled}")

# Step 3: IQR outlier detection
q1 = np.percentile(known_incomes, 25)
q3 = np.percentile(known_incomes, 75)
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
print(f"\nIQR outlier detection: Q1={q1:,.0f}, Q3={q3:,.0f}, IQR={iqr:,.0f}")
print(f"Fences: [{lower_fence:,.0f}, {upper_fence:,.0f}]")

outliers = known_incomes[(known_incomes < lower_fence) | (known_incomes > upper_fence)]
print(f"Outliers found: {outliers}")  # None in this case — data is clean

# Step 4: Standardize city names
city_map = {'new york': 'New York', 'nyc': 'New York', 'NYC': 'New York',
            'boston': 'Boston'}
cities_clean = [city_map.get(c.lower(), c) for c in data['city']]
print(f"\nCities before: {data['city']}")
print(f"Cities after:  {cities_clean}")
# Now we have 2 unique cities instead of 6 variations
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Data Cleaning — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/data-cleaning |
| Handling Missing Data — StatQuest | Video (10 min) | https://www.youtube.com/watch?v=P_iMSYQnqAc |
| Outlier Detection — Khan Academy | Interactive | https://www.khanacademy.org/math/statistics-probability/summarizing-quantitative-data/box-whisker-plots/v/constructing-a-box-and-whisker-plot |
| Data Cards Playbook — Google PAIR | Guide | https://sites.research.google/datacardsplaybook |
| Feature Engineering — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/feature-engineering |

---

### Lesson 24: Choosing the Right Approach

One of the biggest mistakes beginners make is reaching for the most complex tool (deep learning!) when a simpler one works better. Choosing the right approach is a critical skill — and it depends on your **data type**, **data size**, **problem type**, and whether a pretrained model already exists.

**The Decision Flowchart:**

| Data Type | Small Data (<1K rows) | Medium (1K-100K) | Large (100K+) |
|---|---|---|---|
| **Tabular** (spreadsheets) | k-NN, Decision Trees | Random Forest, XGBoost | XGBoost, Neural Nets |
| **Images** | Pretrained model (transfer learning) | Fine-tune pretrained | Train from scratch possible |
| **Text** | Use an LLM API (GPT, Claude) | Fine-tune an LLM | Train custom NLP model |
| **Time Series** | ARIMA, simple baselines | Prophet, LSTM | Transformer-based models |

**Pretrained vs. train-from-scratch:** Training an image classifier from scratch requires millions of images and GPU-weeks of compute. But a pretrained model like ResNet was already trained on millions of images — you can **fine-tune** it on your specific task with just 100 images in minutes. This is **transfer learning**, and it's why most real-world AI projects don't start from zero.

**Math Connection (ML2 — Algebra & Functions):**

**The No Free Lunch Theorem** (informally): there is no single algorithm that is best for all problems. A model that's great at classifying images may be terrible at predicting stock prices. The "best" model depends on the **shape** of your data.

**The Bias-Variance Tradeoff** is the central tension in ML:

- **High bias** (underfitting): the model is too simple to capture the pattern. Like fitting a straight line to data that curves — it systematically misses the shape.
- **High variance** (overfitting): the model is too complex and memorizes noise. Like drawing a wiggly line through every single data point — perfect on training data, terrible on new data.
- **The sweet spot**: enough complexity to capture the real pattern but not so much that it memorizes noise.

*Worked example:*

Predicting test scores from hours studied. The true relationship is slightly curved (diminishing returns after ~8 hours).

- **Underfit** (linear model): y = 10x + 20. Training error: 15 points. Test error: 16 points. Consistent but wrong.
- **Overfit** (degree-20 polynomial): passes through every training point. Training error: 0. Test error: 45 points. Memorized the training data.
- **Just right** (degree-2 polynomial): y = -0.5x² + 12x + 15. Training error: 5 points. Test error: 7 points.

```python
import numpy as np

# Demonstrating bias-variance tradeoff
np.random.seed(42)

# True relationship: slightly curved (diminishing returns)
def true_function(x):
    return -0.5 * x**2 + 12 * x + 15

# Generate training data with noise
X_train = np.sort(np.random.uniform(1, 10, 15))
y_train = true_function(X_train) + np.random.normal(0, 5, 15)

# Generate test data (different noise)
X_test = np.sort(np.random.uniform(1, 10, 10))
y_test = true_function(X_test) + np.random.normal(0, 5, 10)

# Fit models of different complexity
from numpy.polynomial import polynomial as P

for degree, label in [(1, "Linear (underfit)"), (2, "Quadratic (just right)"), (12, "Degree-12 (overfit)")]:
    # Fit polynomial
    coeffs = np.polyfit(X_train, y_train, degree)
    poly = np.poly1d(coeffs)
    
    # Calculate errors
    train_error = np.mean((y_train - poly(X_train))**2)
    test_error = np.mean((y_test - poly(X_test))**2)
    
    print(f"{label:30s} | Train MSE: {train_error:6.1f} | Test MSE: {test_error:6.1f}")

# You'll see:
# Linear: moderate train AND test error (underfit — too simple)
# Quadratic: low train error, slightly higher test error (good fit)
# Degree-12: near-zero train error, HUGE test error (overfit — memorized noise)
```

**Key takeaway:** Always evaluate on data the model has **never seen**. If training error is much lower than test error, you're overfitting.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| scikit-learn Algorithm Cheat Sheet | Visual guide | https://scikit-learn.org/stable/tutorial/machine_learning_map |
| Bias-Variance Tradeoff — StatQuest | Video (7 min) | https://www.youtube.com/watch?v=EuBBz3bI-aA |
| Choosing the Right ML Algorithm — Google | Course module | https://developers.google.com/machine-learning/crash-course |
| Fast.ai — Practical Deep Learning (Lesson 1) | Video course | https://course.fast.ai |
| Hugging Face Models by Task | Model hub | https://huggingface.co/models |

---

### Lesson 25: Build Day 1 — Scaffold Your Domain Project

This is where theory meets practice. You'll build a **complete ML pipeline** for a real problem in a domain you chose in Lesson 22. The structure of every ML project follows the same pattern — learning this pattern once means you can tackle any problem.

**The ML Project Pipeline:**

```
1. Load data → 2. Explore (EDA) → 3. Clean & preprocess → 4. Split train/test
→ 5. Train model → 6. Evaluate → 7. Iterate
```

**The most important rule in ML: split your data BEFORE training.**

Think of it like studying for a test. If you study using the exact questions that will appear on the exam, you'll get a perfect score — but you haven't actually learned the material. You'd fail a different exam. The same applies to ML: if the model sees the test data during training, it can "memorize" those examples and appear to perform well, but it won't generalize to real-world data.

**Math Connection (ML2 — Algebra & Functions):**

**Train/test split** — typically 80% for training, 20% for testing. The split must be **random** so both sets represent the full dataset. If your data is sorted by date and you take the last 20%, your test set might only contain December data — not representative at all.

*Worked example:* You have 100 images of cats and dogs (50 each). An 80/20 split gives:
- Training set: 80 images (ideally ~40 cats, ~40 dogs)
- Test set: 20 images (ideally ~10 cats, ~10 dogs)

If by bad luck all 20 test images are cats, your test doesn't evaluate dog detection at all. **Stratified splitting** ensures the class proportions are preserved.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Complete ML pipeline template — adapt this for your domain project

# Step 1: Create sample data (replace with your real dataset)
np.random.seed(42)
n = 200
# Features: hours_studied, sleep_hours, attendance_pct
X = np.column_stack([
    np.random.uniform(1, 10, n),    # hours studied
    np.random.uniform(4, 9, n),     # sleep hours
    np.random.uniform(50, 100, n),  # attendance %
])
# Target: exam passed (1) or failed (0)
score = 3*X[:,0] + 2*X[:,1] + 0.5*X[:,2] + np.random.normal(0, 10, n)
y = (score > np.median(score)).astype(int)  # Top half passes

# Step 2: Train/test split (ALWAYS do this before anything else)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {len(X_train)} samples")
print(f"Test set:     {len(X_test)} samples")
print(f"Training class balance: {np.mean(y_train):.1%} passed")
print(f"Test class balance:     {np.mean(y_test):.1%} passed")

# Step 3: Scale features (fit on train only, then transform both)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use train's mean/std!

# Step 4: Train a baseline model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Step 5: Evaluate
train_acc = knn.score(X_train_scaled, y_train)
test_acc = knn.score(X_test_scaled, y_test)
print(f"\nk-NN (k=5): Train accuracy={train_acc:.1%}, Test accuracy={test_acc:.1%}")

# If train >> test accuracy → overfitting!
# If both are low → underfitting or bad features
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| scikit-learn Train/Test Split | Documentation | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html |
| ML Project Checklist — Google | Guide | https://developers.google.com/machine-learning/guides/rules-of-ml |
| Practical Python Projects — freeCodeCamp | Video tutorials | https://www.youtube.com/c/Freecodecamp |
| Google Colab Tips | Notebook platform | https://colab.research.google.com |

---

### Lesson 26: Build Day 2 — Evaluate & Present

Building a model is only half the job. The other half is **evaluating it honestly** and **communicating results clearly**. A model that appears to be 95% accurate might be useless (as we saw with the accuracy paradox). This lesson teaches you the full evaluation toolkit.

**The Confusion Matrix — Your Evaluation Foundation**

For any binary classifier (yes/no, spam/not-spam, cancer/healthy), there are exactly four outcomes:

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actually Positive** | True Positive (TP) | False Negative (FN) — "missed it" |
| **Actually Negative** | False Positive (FP) — "false alarm" | True Negative (TN) |

From these four numbers, you can derive every evaluation metric:

**Math Connection (ML2 — Algebra & Functions):**

- **Accuracy** = (TP + TN) / total — overall correctness, but misleading with imbalanced classes
- **Precision** = TP / (TP + FP) — "of everything I flagged positive, how many really were?"
- **Recall** = TP / (TP + FN) — "of all actual positives, how many did I catch?"
- **F1 Score** = 2 × (Precision × Recall) / (Precision + Recall) — the **harmonic mean**

*Worked example:* An email spam detector on 1000 emails (200 spam, 800 legit):

| | Predicted Spam | Predicted Legit |
|---|---|---|
| **Actually Spam** | TP = 180 | FN = 20 |
| **Actually Legit** | FP = 30 | TN = 770 |

- Accuracy = (180 + 770) / 1000 = **95%**
- Precision = 180 / (180 + 30) = **85.7%** — "when it says spam, it's right 85.7% of the time"
- Recall = 180 / (180 + 20) = **90%** — "it catches 90% of all spam"
- F1 = 2 × (0.857 × 0.9) / (0.857 + 0.9) = **87.8%**

Why **harmonic mean** instead of regular mean? If precision = 100% and recall = 1%:
- Regular mean = (100 + 1) / 2 = 50.5% — sounds OK!
- Harmonic mean = 2 × (1.0 × 0.01) / (1.0 + 0.01) = **1.98%** — sounds bad, as it should

The harmonic mean penalizes extreme imbalance, which is what you want.

**Math Connection (ML3 — Advanced):**

**ROC Curve and AUC:** Most classifiers don't just output "yes/no" — they output a probability (e.g., "87% likely spam"). You choose a **threshold** to convert probability to a decision. The ROC curve plots True Positive Rate vs. False Positive Rate at every possible threshold. The **Area Under the Curve (AUC)** summarizes performance in a single number: AUC = 0.5 means random guessing, AUC = 1.0 means perfect. This connects to **integral calculus** — AUC is literally ∫₀¹ TPR(FPR) dFPR.

```python
import numpy as np

# Confusion matrix and all metrics from scratch
def evaluate_classifier(y_true, y_pred):
    """Calculate all classification metrics."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Confusion Matrix:")
    print(f"  TP={tp}  FN={fn}")
    print(f"  FP={fp}  TN={tn}")
    print(f"\nAccuracy:  {accuracy:.1%}")
    print(f"Precision: {precision:.1%}")
    print(f"Recall:    {recall:.1%}")
    print(f"F1 Score:  {f1:.1%}")
    return accuracy, precision, recall, f1

# Spam detector example
y_true = np.array([1]*200 + [0]*800)  # 200 spam, 800 legit
# Simulate predictions: catches 180/200 spam, 30 false alarms
y_pred = np.array([1]*180 + [0]*20 + [1]*30 + [0]*770)

print("=== Spam Detector ===")
evaluate_classifier(y_true, y_pred)

# Compare: harmonic mean vs arithmetic mean
precision, recall = 1.0, 0.01
arithmetic = (precision + recall) / 2
harmonic = 2 * precision * recall / (precision + recall)
print(f"\nPrecision=100%, Recall=1%:")
print(f"  Arithmetic mean: {arithmetic:.1%}")  # 50.5% — misleading!
print(f"  Harmonic mean:   {harmonic:.1%}")    # 1.98% — honest!
```

**Weeks 8-9 Project:** A complete domain AI prototype:
1. Real dataset from your chosen domain
2. At least 2 algorithms compared (e.g., k-NN vs. linear regression)
3. Proper train/test split and evaluation metrics
4. Confusion matrix or residual analysis
5. 5-minute demo presentation: problem → data → approach → results → what's next

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Confusion Matrix — StatQuest | Video (7 min) | https://www.youtube.com/watch?v=Kdsp6soqA7o |
| ROC and AUC — StatQuest | Video (16 min) | https://www.youtube.com/watch?v=4jRBRDbJemM |
| Precision and Recall — Google ML Crash Course | Free course | https://developers.google.com/machine-learning/crash-course/classification |
| F1 Score Explained — Towards Data Science | Article | https://towardsdatascience.com/accuracy-precision-recall-or-f1-331fb37c5cb9 |
| scikit-learn Metrics | Documentation | https://scikit-learn.org/stable/modules/model_evaluation.html |

---

