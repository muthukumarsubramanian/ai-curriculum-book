## Week 6: Statistics, Distributions & Data Literacy

### Lesson 16: Descriptive Statistics — Summarizing the World

Before any AI model can learn from data, you need to **understand** that data. Descriptive statistics gives you the tools to summarize thousands or millions of data points into a handful of meaningful numbers. Every single machine learning project begins here — if you don't know your data, your model won't either.

Think of it this way: if someone hands you a spreadsheet with 10,000 rows of patient records and asks "can AI predict who will get diabetes?", your first move is never to build a model. It's to ask: what does this data *look like*?

**The Big Three: Mean, Median, Mode**

These three numbers each answer the question "what's a typical value?" in different ways.

**Mean** (average) = sum of all values ÷ count. It uses every data point, which makes it sensitive to extreme values.

**Median** = the middle value when all data is sorted. It ignores extremes entirely — one billionaire in a room of teachers doesn't change the median salary.

**Mode** = the most frequently occurring value. Useful for categorical data (what's the most common eye color?) and for spotting peaks in distributions.

*Worked example — when mean and median disagree:*

Imagine 5 households with annual incomes: $30K, $35K, $40K, $45K, $500K.

- Mean = (30 + 35 + 40 + 45 + 500) / 5 = $130K
- Median = $40K (the middle value when sorted)

The mean says the "typical" household earns $130K, but 4 out of 5 households earn well under $50K. The median ($40K) is far more representative. This is exactly why economists report **median** household income, not mean. And it's why AI practitioners must choose their summary statistics carefully — using the wrong one can mislead your entire analysis.

```python
import numpy as np

incomes = [30000, 35000, 40000, 45000, 500000]

mean_income = np.mean(incomes)
median_income = np.median(incomes)

print(f"Mean:   ${mean_income:,.0f}")    # → $130,000
print(f"Median: ${median_income:,.0f}")  # → $40,000
print(f"Difference: ${mean_income - median_income:,.0f}")  # → $90,000

# When mean >> median, the data is "right-skewed" (pulled by large values)
# This happens with: income, house prices, social media followers, city populations
```

**Math Connection (ML1 — Foundational):**

You've calculated averages since 5th grade. Now see why it matters: every AI model computes means internally. When a model is trained, it often starts by centering the data — subtracting the mean from every value so the data clusters around zero. This makes learning faster and more stable.

*Worked example:* Test scores are [72, 85, 90, 88, 95]. Mean = (72+85+90+88+95)/5 = 430/5 = 86. Centered scores: [-14, -1, 4, 2, 9]. Now the model sees "how far from typical" each score is, rather than the raw number.

**Math Connection (ML2 — Algebra & Functions):**

**Variance** measures how spread out the data is. The formula: σ² = Σ(xᵢ - μ)² / n

Why square the differences? Because some differences are negative and some positive — squaring makes them all positive and penalizes large deviations more heavily.

**Standard deviation** (σ) = √variance. It's in the same units as your data, making it more interpretable than variance.

*Worked example:* Two classes took the same test.

Class A scores: [85, 90, 88, 92, 86] — Mean = 88.2
- Differences from mean: [-3.2, 1.8, -0.2, 3.8, -2.2]
- Squared differences: [10.24, 3.24, 0.04, 14.44, 4.84]
- Variance = (10.24 + 3.24 + 0.04 + 14.44 + 4.84) / 5 = 32.8 / 5 = 6.56
- Standard deviation = √6.56 ≈ 2.56

Class B scores: [50, 100, 70, 95, 60] — Mean = 75.0
- Variance = 370.0, Standard deviation ≈ 19.24

Class A is tightly clustered (σ ≈ 2.6) while Class B is wildly spread (σ ≈ 19.2). An AI model trained on Class A-style data would be very confident in its predictions but might fail on unusual inputs. Class B data is harder to learn from but produces more robust models.

```python
import numpy as np

class_a = [85, 90, 88, 92, 86]
class_b = [50, 100, 70, 95, 60]

for name, scores in [("Class A", class_a), ("Class B", class_b)]:
    arr = np.array(scores)
    mean = np.mean(arr)
    variance = np.var(arr)
    std = np.std(arr)
    print(f"{name}: mean={mean:.1f}, variance={variance:.1f}, std={std:.2f}")

# Class A: mean=88.2, variance=6.56, std=2.56
# Class B: mean=75.0, variance=370.00, std=19.24

# Pandas makes this even easier with real datasets:
import pandas as pd

# Load the classic Titanic dataset
# df = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')
# print(df['Age'].describe())  # count, mean, std, min, 25%, 50%, 75%, max — all in one line!
```

**Why this matters for AI:** Before training, most ML algorithms require you to **standardize** your features using the formula: z = (x - μ) / σ. This transforms every feature to have mean=0 and std=1, so no single feature dominates just because it has bigger numbers. You'll use this in nearly every ML project from here forward.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Statistics Fundamentals — StatQuest | Video playlist | https://www.youtube.com/playlist?list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9 |
| Descriptive Statistics — Khan Academy | Interactive course | https://www.khanacademy.org/math/statistics-probability/summarizing-quantitative-data |
| Pandas Getting Started — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/pandas |
| Intro to Statistics — Udacity (free) | Video course | https://www.udacity.com/course/intro-to-statistics--st101 |
| Seeing Theory — Brown University | Interactive visuals | https://seeing-theory.brown.edu/basic-probability |

---

### Lesson 17: Probability Distributions — The Shape of Data

Data has **shape**. If you plot a histogram of human heights, you get a bell curve. If you plot income, you get a long tail stretching right. If you roll a fair die 10,000 times, every face appears roughly equally. These shapes are called **probability distributions**, and they are fundamental to AI because they tell you what to expect from data — and what counts as surprising.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 600 380" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .nd-axis { stroke: #64748b; stroke-width: 2; }
      .nd-grid { stroke: #e2e8f0; stroke-width: 1; }
      .nd-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #64748b; text-anchor: middle; }
      .nd-value { font-family: 'JetBrains Mono', monospace; font-size: 11px; fill: #3b82f6; text-anchor: middle; }
      .nd-percent { font-family: 'Inter', sans-serif; font-size: 11px; fill: #0f172a; text-anchor: middle; font-weight: 600; }
      .nd-title { font-family: 'Inter', sans-serif; font-size: 14px; fill: #334155; font-weight: 600; }
      @media (prefers-color-scheme: dark) {
        .nd-axis { stroke: #475569;         .nd-percent { fill: #e2e8f0; }
        .nd-title { fill: #cbd5e1; }
      }
        .nd-grid { stroke: #334155; }
        .nd-label { fill: #94a3b8; }
        .nd-value { fill: #60a5fa; }
        .nd-percent { fill: #e2e8f0; }
        .nd-title { fill: #cbd5e1; }
              .nd-title { fill: #cbd5e1; }
      }
    </style>
  </defs>
  <!-- Title -->
  <text x="300" y="25" class="nd-title">Normal Distribution (Bell Curve)</text>
  <!-- Axes -->
  <line x1="50" y1="320" x2="550" y2="320" class="nd-axis"/>
  <line x1="50" y1="50" x2="50" y2="320" class="nd-axis"/>
  <!-- Bell curve path -->
  <path d="M 60,280 Q 100,240 130,180 Q 160,120 200,80 Q 240,50 300,45 Q 360,50 400,80 Q 440,120 470,180 Q 500,240 540,280" fill="#3b82f6" opacity="0.15" stroke="#3b82f6" stroke-width="2.5"/>
  <!-- Standard deviation lines -->
  <line x1="300" y1="50" x2="300" y2="320" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="3,3"/>
  <text x="300" y="340" class="nd-label">μ (mean)</text>

  <!-- -2σ line -->
  <line x1="150" y1="50" x2="150" y2="320" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>
  <text x="150" y="340" class="nd-label">-2σ</text>

  <!-- -1σ line -->
  <line x1="225" y1="50" x2="225" y2="320" stroke="#f59e0b" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>
  <text x="225" y="340" class="nd-label">-1σ</text>

  <!-- +1σ line -->
  <line x1="375" y1="50" x2="375" y2="320" stroke="#f59e0b" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>
  <text x="375" y="340" class="nd-label">+1σ</text>

  <!-- +2σ line -->
  <line x1="450" y1="50" x2="450" y2="320" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>
  <text x="450" y="340" class="nd-label">+2σ</text>

  <!-- Percentage labels -->
  <text x="300" y="140" class="nd-percent">68%</text>
  <text x="300" y="155" class="nd-label" style="font-size:10px">within 1σ</text>

  <text x="300" y="90" class="nd-percent">95%</text>
  <text x="300" y="105" class="nd-label" style="font-size:10px">within 2σ</text>
</svg>
<div class="diagram-caption">Figure: Figure: Normal distribution showing mean (μ), standard deviations (σ), and probability ranges</div>
</div>

Understanding distributions is like understanding the terrain before building a road. The shape of your data determines which algorithms will work, how to detect anomalies, and what "normal" even means.

**The Three Distributions You'll See Everywhere**

**Normal (Gaussian) Distribution — The Bell Curve:** Most values cluster near the middle, with fewer and fewer values as you move to the extremes. Heights, test scores, measurement errors, and many natural phenomena follow this pattern. It's the most important distribution in statistics and ML.

**Skewed Distribution:** One tail is much longer than the other. Income is right-skewed (most people earn moderate amounts, a few earn millions). Social media followers are extremely right-skewed (most accounts have few followers, a tiny fraction have millions). When your data is skewed, the mean gets pulled toward the tail, making it misleading.

**Uniform Distribution:** Every outcome is equally likely. Rolling a fair die, generating a random number between 0 and 1, or shuffling a deck of cards. AI uses uniform distributions for random initialization of neural network weights.

**Math Connection (ML1 — Foundational):**

A **histogram** is just a tally chart turned into a bar graph. Take 20 students' heights in cm: [152, 155, 158, 160, 160, 162, 163, 163, 164, 165, 165, 165, 166, 167, 168, 170, 172, 175, 178, 180]. Group them into bins:

- 150-159: |||  (3 students)
- 160-169: ||||||||||  (10 students)
- 170-179: ||||  (4 students)
- 180-189: |  (1 student — it's probably not a few more than you'd think — most cluster in the middle)

That's the bell curve emerging! Most students are near the average, and fewer are at the extremes.

```python
import numpy as np

# Generate 1000 random heights (mean=165cm, std=7cm)
np.random.seed(42)
heights = np.random.normal(loc=165, scale=7, size=1000)

# Make a simple text histogram
bins = [145, 150, 155, 160, 165, 170, 175, 180, 185]
counts, _ = np.histogram(heights, bins=bins)

print("Height Distribution (1000 students):")
for i in range(len(counts)):
    bar = "█" * (counts[i] // 5)
    print(f"  {bins[i]}-{bins[i+1]}cm: {bar} ({counts[i]})")

# You'll see a bell shape — most values near 165, fewer at extremes
```

**Math Connection (ML2 — Algebra & Functions):**

The **normal distribution formula** looks intimidating but every piece has a purpose:

f(x) = (1 / σ√(2π)) × e^(-(x-μ)² / 2σ²)

Breaking it down:
- **μ** (mu) = the mean, the center peak of the bell
- **σ** (sigma) = standard deviation, controls the width
- **e** ≈ 2.718, the base of natural logarithms
- The **(x-μ)²** in the exponent means: the farther x is from the mean, the smaller f(x) becomes
- The **1/σ√(2π)** ensures the total area under the curve = 1 (since it represents all probabilities)

**The 68-95-99.7 Rule:** This is how AI decides what's "normal" vs. "anomalous":
- 68% of data falls within 1σ of the mean
- 95% falls within 2σ
- 99.7% falls within 3σ

Anything beyond 3σ is extremely unusual — only 0.3% of data. Anomaly detection algorithms flag these points.

*Worked example — Z-scores:*

Average student height is 165cm with σ = 7cm. A student is 180cm tall. How unusual is that?

z = (x - μ) / σ = (180 - 165) / 7 = 15 / 7 ≈ 2.14

This means 180cm is 2.14 standard deviations above the mean. Using the 68-95-99.7 rule, about 95% of students are within 2σ (151-179cm), so this student is in roughly the top 2-3%. Unusual but not extreme.

```python
import numpy as np

# Z-score calculation
height = 180
mean = 165
std = 7

z_score = (height - mean) / std
print(f"Height: {height}cm")
print(f"Z-score: {z_score:.2f}")
print(f"This is {z_score:.2f} standard deviations above the mean")

# What percentage of people are shorter?
from scipy import stats  # if available
# percentile = stats.norm.cdf(z_score) * 100
# print(f"Taller than {percentile:.1f}% of people")

# Manual approximation using the 68-95-99.7 rule:
# z ≈ 2.14 → roughly 98.4% of people are shorter
# So this person is in the top ~1.6%

# Normalize an entire dataset (this is what ML algorithms do before training)
scores = np.array([72, 85, 90, 88, 95, 78, 82, 91, 87, 76])
z_scores = (scores - np.mean(scores)) / np.std(scores)
print(f"\nOriginal scores: {scores}")
print(f"Z-scores: {np.round(z_scores, 2)}")
print(f"Z-score mean: {np.mean(z_scores):.4f}")  # → 0.0
print(f"Z-score std:  {np.std(z_scores):.4f}")   # → 1.0
```

**Why this matters for AI:** Almost every ML algorithm assumes your data is roughly normally distributed, or at least transforms it to be. When you call `StandardScaler()` in scikit-learn (which you'll use in almost every project), it applies the z-score formula to every feature. Understanding *why* this works — and when it doesn't (skewed data needs different treatment) — is the difference between a good model and a broken one.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Normal Distribution — 3Blue1Brown | Video (22 min) | https://www.youtube.com/watch?v=zeJD6dqJ5lo |
| Probability Distributions — Khan Academy | Interactive | https://www.khanacademy.org/math/statistics-probability/modeling-distributions-of-data |
| StatQuest: Probability vs Likelihood | Video (5 min) | https://www.youtube.com/watch?v=pYxNSUDSFH4 |
| Probability — Khan Academy | Free course | https://www.khanacademy.org/math/statistics-probability/probability-library |
| Interactive Normal Distribution | Web tool | https://www.mathsisfun.com/data/standard-normal-distribution-table.html |

---

### Lesson 18: Data Analytics — From Numbers to Insights

Before you build any AI model, you must **explore your data**. This process — called **Exploratory Data Analysis (EDA)** — is where you discover patterns, spot problems, and form hypotheses. Skipping EDA is like building a house without inspecting the land first.

**The Data Science Lifecycle:**

Every data project follows this cycle: **Question → Collect → Clean → Explore → Model → Communicate**. Most beginners rush to the "Model" step. Professionals spend 60-80% of their time on Clean and Explore. Why? Because a great model trained on bad or misunderstood data produces garbage.

**The EDA Toolkit:**

The core EDA techniques, each answering a different question:

- **Histograms**: "What does the distribution of this column look like?" (Lesson 17)
- **Scatter plots**: "How do two variables relate to each other?"
- **Box plots**: "What's the spread and where are the outliers?"
- **Correlation heatmaps**: "Which features move together?"
- **GroupBy analysis**: "How do statistics differ across categories?" (e.g., survival rate by passenger class on the Titanic)

```python
import numpy as np
import pandas as pd

# Create a sample dataset: student study data
np.random.seed(42)
n = 50
hours_studied = np.random.uniform(1, 10, n)
sleep_hours = np.random.uniform(4, 9, n)
# Exam score depends on study hours (positive) and sleep (positive), plus noise
exam_score = 40 + 5 * hours_studied + 3 * sleep_hours + np.random.normal(0, 5, n)
exam_score = np.clip(exam_score, 0, 100)

df = pd.DataFrame({
    'hours_studied': np.round(hours_studied, 1),
    'sleep_hours': np.round(sleep_hours, 1),
    'exam_score': np.round(exam_score, 1)
})

# Quick summary — this is always your first move
print(df.describe())
#        hours_studied  sleep_hours  exam_score
# count      50.0          50.0        50.0
# mean        5.3           6.5        79.2
# std         2.7           1.4         ...
# min         1.1           4.1         ...

# GroupBy: split students into "low study" (<5h) and "high study" (≥5h)
df['study_group'] = df['hours_studied'].apply(lambda x: 'High (≥5h)' if x >= 5 else 'Low (<5h)')
print("\nAverage exam score by study group:")
print(df.groupby('study_group')['exam_score'].mean())
# Low (<5h):  ~67.5
# High (≥5h): ~88.3 — studying more is clearly associated with higher scores
```

**Math Connection (ML2 — Algebra & Functions):**

**Correlation coefficient (r)** measures the strength and direction of a linear relationship between two variables. It ranges from -1 to +1:
- **r = +1**: perfect positive relationship (as x goes up, y goes up proportionally)
- **r = 0**: no linear relationship
- **r = -1**: perfect negative relationship (as x goes up, y goes down)

*Worked example:*

Study hours and exam scores for 5 students:
| Hours (x) | Score (y) |
|---|---|
| 2 | 65 |
| 4 | 75 |
| 6 | 82 |
| 8 | 90 |
| 10 | 95 |

By inspection, more study → higher scores. Computing r (using the formula or Python): r ≈ 0.99 — nearly perfect positive correlation.

**Critical warning: Correlation ≠ Causation.** Ice cream sales and drowning deaths are correlated (r ≈ 0.8). Does ice cream cause drowning? No — both increase in summer due to hot weather (a **confounding variable**). AI models can learn these spurious correlations and make dangerous predictions if you're not careful.

**Math Connection (ML3 — Advanced):**

**Covariance** measures how two variables move together:

Cov(X,Y) = Σ(xᵢ - μₓ)(yᵢ - μᵧ) / n

If both variables tend to be above (or below) their means simultaneously, covariance is positive. If one is above while the other is below, covariance is negative.

The problem: covariance depends on the scale of the variables. Height in cm vs. meters gives different covariance values. **Correlation** fixes this by normalizing:

r = Cov(X,Y) / (σₓ × σᵧ)

This normalizes to [-1, 1] regardless of units. This same idea — normalizing dot products by magnitudes — appears later in **cosine similarity** (used in word embeddings) and **attention scores** in transformers.

```python
import numpy as np

# Correlation: the math behind it
x = np.array([2, 4, 6, 8, 10])  # study hours
y = np.array([65, 75, 82, 90, 95])  # exam scores

# Step-by-step correlation calculation
mean_x, mean_y = np.mean(x), np.mean(y)
deviations_x = x - mean_x  # [-4, -2, 0, 2, 4]
deviations_y = y - mean_y  # [-16.4, -6.4, 0.6, 8.6, 13.6]

covariance = np.mean(deviations_x * deviations_y)
std_x, std_y = np.std(x), np.std(y)
correlation = covariance / (std_x * std_y)

print(f"Covariance: {covariance:.2f}")
print(f"Correlation (r): {correlation:.4f}")
# r ≈ 0.9934 — very strong positive relationship

# Verify with numpy (one line!)
print(f"NumPy correlation: {np.corrcoef(x, y)[0, 1]:.4f}")

# Correlation matrix for a full dataset (what a heatmap visualizes)
data = np.column_stack([x, y, np.random.randn(5)])  # add a random column
labels = ['Study Hours', 'Exam Score', 'Random']
corr_matrix = np.corrcoef(data.T)
print("\nCorrelation Matrix:")
for i, label in enumerate(labels):
    row = " ".join(f"{corr_matrix[i,j]:+.2f}" for j in range(len(labels)))
    print(f"  {label:>12}: {row}")
# Study Hours and Exam Score: r ≈ 0.99
# Random column: r ≈ 0.00 with both (no relationship, as expected)
```

**Week 6 Project:** Build a complete EDA notebook on a dataset of your choice (from Kaggle, government open data, or Hugging Face Datasets). Include: 5 visualizations, 3 statistical measures, 3 insights, and 1 correlation analysis. Write up findings as if presenting to a non-technical audience.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Data Visualization — Kaggle Learn | Free micro-course | https://www.kaggle.com/learn/data-visualization |
| Python Data Science Handbook (free online) | Textbook | https://jakevdp.github.io/PythonDataScienceHandbook |
| Seaborn Tutorial — Official | Documentation | https://seaborn.pydata.org/tutorial.html |
| Correlation vs Causation — MinutePhysics | Video (3 min) | https://www.youtube.com/watch?v=GtV-VYdNt_g |
| Google Data Analytics Certificate (audit free) | Video course | https://www.coursera.org/professional-certificates/google-data-analytics |
| Plotly Express — Interactive Charts | Free tool + docs | https://plotly.com/python/plotly-express |

---

