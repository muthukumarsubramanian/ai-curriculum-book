## Week 1: Orientation & The AI Landscape

### Lesson 1: Welcome to the World of AI

Artificial Intelligence is software that can perform tasks that normally require human intelligence — recognizing faces, understanding speech, making decisions, creating art. But unlike traditional software where a programmer writes explicit rules ("if temperature > 100, turn on fan"), AI **learns patterns from data** and makes predictions based on those patterns.

**What AI is NOT:** AI is not conscious, it doesn't "think" the way you do, and it doesn't have goals or desires. Current AI (called "narrow AI") is extremely good at specific tasks but cannot generalize the way humans can. A model that generates beautiful art cannot play chess, and a chess AI cannot hold a conversation.

**Where you already encounter AI every day:**
- **Autocomplete** on your phone predicts the next word you'll type
- **Spotify/YouTube** recommends songs and videos based on what you've watched
- **Face unlock** on your phone recognizes your face
- **Spam filters** in email decide which messages are junk
- **Google Search** ranks billions of pages to find what you need

**The key idea:** Every AI system makes **predictions** with some level of **confidence**.

**Math Connection (ML1 — Foundational):**

When your phone's face unlock works, it's making a prediction: "I'm 98.7% confident this is the owner's face." That confidence score is just a percentage — the same kind you use in math class.

*Worked example:* An AI looks at a photo and outputs these confidence scores:
- Cat: 87%
- Dog: 9%
- Rabbit: 3%
- Other: 1%

These must add up to 100% (or 1.0). The model picks "Cat" because it has the highest score. This is called the **argmax** — the argument (choice) with the maximum value.

```python
# Your first AI concept in code
confidences = {"cat": 0.87, "dog": 0.09, "rabbit": 0.03, "other": 0.01}

# Check they sum to 1.0
print(sum(confidences.values()))  # → 1.0

# Find the prediction (argmax)
prediction = max(confidences, key=confidences.get)
print(f"Prediction: {prediction}")  # → Prediction: cat
```

**Try it:** Estimate the probability of these everyday events — you're doing what an AI does:
- Coin flip lands heads: 50%
- It rains tomorrow: ???%
- You'll eat lunch today: ???%
- A random YouTube video has over 1M views: ???%

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Elements of AI (Univ. of Helsinki) — Chapter 1 | Interactive course | https://www.elementsofai.com |
| CrashCourse AI #1 — "What Is AI?" | Video (11 min) | https://www.youtube.com/watch?v=a0_lo_GDcFw |
| Google AI Essentials | Free course | https://grow.google/certificates/ai-essentials |
| AI For Everyone — Andrew Ng (Week 1) | Video course | https://www.deeplearning.ai/courses/ai-for-everyone |
| But what is a neural network? — 3Blue1Brown | Video (19 min) | https://www.youtube.com/watch?v=aircAruvnKk |

---

### Lesson 2: How Did We Get Here?

AI has a 75-year history of big dreams, harsh winters, and sudden breakthroughs.

**The timeline:**
- **1950** — Alan Turing asks "Can machines think?" and proposes the Turing Test
- **1956** — The term "Artificial Intelligence" is coined at Dartmouth conference
- **1980s** — Expert systems: hand-coded rules ("if patient has fever AND cough, suggest flu"). Worked in narrow domains but couldn't scale.
- **1997** — IBM's Deep Blue beats world chess champion Garry Kasparov
- **2012** — AlexNet wins ImageNet competition by a huge margin using deep learning. This is the moment everything changed.
- **2017** — Google publishes "Attention Is All You Need" — the transformer architecture that powers ChatGPT, Claude, and every modern LLM
- **2022** — ChatGPT launches and reaches 100 million users in 2 months
- **2024** — AI agents, multimodal models (text + image + video), and open-source models go mainstream

**The key insight:** Most AI progress came from **more data + more compute**, not fundamentally smarter algorithms. The transformer architecture from 2017 is essentially the same architecture powering today's most capable models — they're just bigger and trained on more data.

**Math Connection (ML1 — Foundational):**

**Exponential growth** is the math behind AI's sudden acceleration. Computing power roughly doubles every 2 years (Moore's Law). This doesn't sound dramatic until you see the numbers:

| Year | Relative Computing Power |
|---|---|
| 2010 | 1× |
| 2012 | 2× |
| 2014 | 4× |
| 2016 | 8× |
| 2018 | 16× |
| 2020 | 32× |
| 2022 | 64× |
| 2024 | 128× |

In 14 years, computers got **128 times faster**. This is the power of 2^7.

```python
# Exponential growth — why AI "suddenly" took off
for year in range(2010, 2026, 2):
    doublings = (year - 2010) // 2
    power = 2 ** doublings
    print(f"{year}: {power}x computing power")

# Output:
# 2010: 1x computing power
# 2012: 2x computing power
# ...
# 2024: 128x computing power
```

*Worked example:* If training GPT-2 (2019) cost $50,000, and compute costs drop by half every 2 years, the same training in 2025 would cost: $50,000 / 2³ = $50,000 / 8 = $6,250. But GPT-4 is ~1000× larger, so: $6,250 × 1000 = $6.25 million. More compute + more data = better AI, but also more expensive.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Brief History of AI — CrashCourse | Video (12 min) | https://www.youtube.com/watch?v=GvYYFloV0aA |
| Timeline of AI — Wikipedia | Reference | https://en.wikipedia.org/wiki/Timeline_of_artificial_intelligence |
| AI For Everyone — Andrew Ng (Week 1) | Video course | https://www.deeplearning.ai/courses/ai-for-everyone |
| Moore's Law explained — Techquickie | Video (5 min) | https://www.youtube.com/watch?v=7uvUiq_jTLM |
| Exponential Growth — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/algebra/x2f8bb11595b61c86:exponential-growth-decay |

---

### Lesson 3: Set Up & Stream Exploration

Before we build anything, you need your toolkit. Everything here is free.

**Your AI toolkit:**

| Tool | What it does | Setup |
|---|---|---|
| Google Colab | Run Python code in your browser — no installation needed | Go to colab.research.google.com, sign in with Google |
| GitHub | Store and share your code | Create account at github.com |
| Hugging Face | Access thousands of AI models and datasets | Create account at huggingface.co |
| Python | The programming language of AI | Already built into Colab |

**Your first Colab notebook:**

```python
# Run this in Google Colab to verify everything works
print("Hello, AI world!")

# Check Python version
import sys
print(f"Python version: {sys.version}")

# Check that key libraries are available
import numpy as np
import pandas as pd
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

# Your first AI-adjacent code: generate random numbers
random_numbers = np.random.randint(0, 10, size=20)
print(f"Random numbers: {random_numbers}")
print(f"Mean: {np.mean(random_numbers):.1f}")
print(f"Max: {np.max(random_numbers)}")
```

**Math Connection (ML1 — Foundational):**

AI tools run on **GPUs** (Graphics Processing Units). A modern GPU can do roughly 100 trillion math operations per second. A single image generation involves about 10 billion multiplications.

*Worked example:* If you could do 1 multiplication per second, generating one image would take you:
- 10,000,000,000 seconds ÷ 60 ÷ 60 ÷ 24 ÷ 365 = **317 years**

A GPU does it in ~3 seconds. That's the scale of computation behind AI.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Google Colab — Getting Started | Interactive notebook | https://colab.research.google.com |
| GitHub for Beginners | Tutorial | https://docs.github.com/en/get-started |
| Hugging Face — Getting Started | Platform | https://huggingface.co/welcome |
| CS50 AI — Harvard (Lecture 0) | Video lecture | https://cs50.harvard.edu/ai |
| Python for Beginners — freeCodeCamp | Video (4.5 hrs) | https://www.youtube.com/watch?v=eWRfhZUzrAc |

---

