## Week 2: Image Generation & Visual AI

### Lesson 4: How AI Generates Images

Modern image generation uses **diffusion models**. The core idea is surprisingly simple: start with pure random noise (TV static), and gradually remove the noise until a clear image emerges.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 700 240" xmlns="http://www.w3.org/2000/svg" style="max-width:560px">
  <defs>
    <style>
      .igp-stage { fill: #eff6ff; stroke: #3b82f6; stroke-width: 2; rx: 8; }
      .igp-arrow { stroke: #3b82f6; stroke-width: 2.5; fill: none; marker-end: url(#arrowhead); }
      .igp-label { font-family: 'Inter', sans-serif; font-size: 13px; fill: #0f172a; text-anchor: middle; font-weight: 500; }
      .igp-sublabel { font-family: 'Inter', sans-serif; font-size: 11px; fill: #64748b; text-anchor: middle; }
      .igp-noise { fill: #e2e8f0; opacity: 0.7; }
      @media (prefers-color-scheme: dark) {
        .igp-stage { fill: #1e3a5f; stroke: #60a5fa;         .igp-label { fill: #e2e8f0; }
        .igp-noise { fill: #94a3b8; }
      }
        .igp-arrow { stroke: #60a5fa; }
        .igp-label { fill: #e2e8f0; }
        .igp-sublabel { fill: #94a3b8; }
        .igp-noise { fill: #475569; }
              .igp-noise { fill: #475569; }
      }
    </style>
    <marker id="arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#3b82f6"/>
    </marker>
  </defs>
  <!-- Stage 1: Text Prompt -->
  <rect x="10" y="80" width="100" height="80" class="igp-stage"/>
  <text x="60" y="115" class="igp-label">Text Prompt</text>
  <text x="60" y="132" class="igp-sublabel">"A sunset"</text>
  <text x="60" y="148" class="igp-sublabel">"over water"</text>

  <!-- Arrow -->
  <path d="M 120 120 L 145 120" class="igp-arrow"/>

  <!-- Stage 2: Text Encoder -->
  <rect x="145" y="80" width="100" height="80" class="igp-stage"/>
  <text x="195" y="115" class="igp-label">Text Encoder</text>
  <text x="195" y="132" class="igp-sublabel">Convert text</text>
  <text x="195" y="148" class="igp-sublabel">to embeddings</text>

  <!-- Arrow -->
  <path d="M 255 120 L 280 120" class="igp-arrow"/>

  <!-- Stage 3: Latent Space (cloud representation) -->
  <circle cx="335" cy="100" r="20" class="igp-noise"/>
  <circle cx="320" cy="115" r="18" class="igp-noise"/>
  <circle cx="350" cy="125" r="16" class="igp-noise"/>
  <circle cx="315" cy="135" r="15" class="igp-noise"/>
  <circle cx="345" cy="110" r="17" class="igp-noise"/>
  <text x="335" y="165" class="igp-label">Latent Space</text>
  <text x="335" y="182" class="igp-sublabel">Noise/vectors</text>

  <!-- Arrow -->
  <path d="M 370 120 L 395 120" class="igp-arrow"/>

  <!-- Stage 4: Diffusion Steps -->
  <g>
    <rect x="395" y="80" width="90" height="80" class="igp-stage"/>
    <text x="440" y="105" class="igp-label">Diffusion</text>
    <text x="440" y="121" class="igp-label">Denoising</text>
    <text x="440" y="140" class="igp-sublabel">Step 1 &gt; 2 &gt; 3</text>
    <text x="440" y="153" class="igp-sublabel">Getting clearer</text>
  </g>

  <!-- Arrow -->
  <path d="M 495 120 L 520 120" class="igp-arrow"/>

  <!-- Stage 5: Final Image -->
  <rect x="520" y="80" width="100" height="80" class="igp-stage"/>
  <rect x="535" y="95" width="70" height="50" fill="#fbbf24" stroke="none"/>
  <circle cx="550" cy="105" r="8" fill="#f97316"/>
  <circle cx="555" cy="95" r="6" fill="#fcd34d"/>
  <text x="570" y="160" class="igp-label">Final Image</text>
  <text x="570" y="177" class="igp-sublabel">Generated!</text>
</svg>
<div class="diagram-caption">Figure: Figure: Image generation pipeline showing text-to-image synthesis through diffusion</div>
</div>

**How diffusion works (step by step):**

1. **Training phase:** Take millions of real images. Gradually add random noise to each one until it's pure static. Train a neural network to predict and remove the noise at each step.

2. **Generation phase:** Start with pure random noise. Ask the network to remove a little noise. Repeat 20-50 times. A coherent image emerges from the chaos.

3. **Text guidance:** A separate model converts your text prompt into a numerical representation (embedding). This embedding steers the denoising process — "a cat sitting on a throne" pushes the denoising toward cat-like and throne-like patterns.

**Why different seeds give different results:** The starting noise is random. Different random starting points lead to different images, even with the same prompt. The seed number controls which specific random noise is used.

**What CFG (Classifier-Free Guidance) scale does:** It controls how strongly the image follows your prompt. Low CFG (1-5) = creative, loose interpretation. High CFG (10-20) = strict adherence but can look artificial.

**Math Connection (ML1 — Foundational):**

Every pixel is a number between 0 (black) and 255 (white). "Random noise" means each pixel gets a random number — no pattern. The AI learns to impose order on this chaos.

*Worked example:* Here's a tiny 4×4 "image" of random noise vs. a simple pattern:

```
Random noise:        Pattern (gradient):
142  37  251  89     0    85   170  255
203  12  178  55     0    85   170  255
67   244  91  130    0    85   170  255
189  23  156  211    0    85   170  255
```

The diffusion model transforms something like the left into something like the right — but with millions of pixels and learned patterns from real images.

```python
import numpy as np

# Simulate what a diffusion model does
np.random.seed(42)

# Step 0: Pure noise (0-255 per pixel)
noise = np.random.randint(0, 256, size=(4, 4))
print("Pure noise:")
print(noise)

# Step 1: Slightly less noisy (blend with a pattern)
target = np.array([[0, 85, 170, 255]] * 4)  # A gradient
step1 = (0.7 * noise + 0.3 * target).astype(int)
print("\nAfter 1 denoising step (30% signal):")
print(step1)

# Step 2: More signal
step2 = (0.3 * noise + 0.7 * target).astype(int)
print("\nAfter more denoising (70% signal):")
print(step2)

# Final: Almost clean
final = (0.05 * noise + 0.95 * target).astype(int)
print("\nNearly done (95% signal):")
print(final)
```

**Math Connection (ML2 — Algebra & Functions):**

An image is a **function** mapping coordinates to colors: f(x, y) → (R, G, B).

Adding noise is adding a random value: noisy_pixel = original_pixel + ε, where ε ~ N(0, σ²) (a random number from a normal distribution).

The model learns the **reverse function**: it predicts ε (the noise) so you can recover: original_pixel = noisy_pixel - predicted_noise.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| How AI Image Generation Works — Computerphile | Video (15 min) | https://www.youtube.com/watch?v=1CIpzeNxIhU |
| Hugging Face Diffusion Course — Unit 1 | Interactive course | https://huggingface.co/learn/diffusion-course |
| Stable Diffusion in 100 Seconds — Fireship | Video (2 min) | https://www.youtube.com/watch?v=l8pRSuU81PU |
| What are Diffusion Models? — Google AI | Blog post | https://www.assemblyai.com/blog/diffusion-models-for-machine-learning-introduction |
| Pixel art and coordinates — Khan Academy | Interactive lesson | https://www.khanacademy.org/computing/pixar/pixels |

---

### Lesson 5: Prompt Engineering as a Craft

The way you write a prompt determines what you get. This isn't just about being descriptive — it's about understanding how AI converts words into numbers and uses those numbers to steer generation.

**Anatomy of a strong image prompt:**
- **Subject:** "a golden retriever puppy"
- **Style:** "oil painting, impressionist style"
- **Lighting:** "soft golden hour lighting"
- **Composition:** "close-up portrait, shallow depth of field"
- **Quality tokens:** "highly detailed, 4K, professional"

**Negative prompts** tell the model what to avoid: "blurry, distorted, extra fingers, low quality"

**Why word choice matters mathematically:**

AI doesn't read words — it converts them into **vectors** (lists of numbers). Each word becomes a point in a high-dimensional space. Words with similar meanings end up close together.

**Math Connection (ML1 — Foundational):**

*Worked example:* Rate 5 animals on 3 scales from 1-10:

| Animal | Size | Friendliness | Speed |
|---|---|---|---|
| Cat | 3 | 7 | 6 |
| Dog | 5 | 9 | 7 |
| Hamster | 1 | 6 | 3 |
| Horse | 9 | 6 | 9 |
| Goldfish | 1 | 3 | 2 |

Each row is a **vector**: Cat = [3, 7, 6]. Dog = [5, 9, 7]. Which animals are most similar? Cat and Dog are close because their numbers are similar. Goldfish and Horse are far apart. This is exactly how AI represents words!

```python
import numpy as np

# Animals as vectors (size, friendliness, speed)
animals = {
    "cat":      np.array([3, 7, 6]),
    "dog":      np.array([5, 9, 7]),
    "hamster":  np.array([1, 6, 3]),
    "horse":    np.array([9, 6, 9]),
    "goldfish": np.array([1, 3, 2])
}

# Calculate distance between every pair
for name1, vec1 in animals.items():
    for name2, vec2 in animals.items():
        if name1 < name2:  # avoid duplicates
            distance = np.sqrt(np.sum((vec1 - vec2) ** 2))
            print(f"{name1:8s} ↔ {name2:8s}: distance = {distance:.2f}")

# Closest pair? That's the most "similar" animals!
```

**Math Connection (ML2 — Algebra & Functions):**

The **distance formula** you learned in geometry is exactly what AI uses:

d = √((x₂-x₁)² + (y₂-y₁)²)

*Worked example:* If "cat" = (3, 7) and "dog" = (5, 9) in a 2D space:
- d = √((5-3)² + (9-7)²) = √(4 + 4) = √8 ≈ 2.83

If "cat" = (3, 7) and "fish" = (1, 2):
- d = √((1-3)² + (2-7)²) = √(4 + 25) = √29 ≈ 5.39

Cat is closer to dog than to fish — matching our intuition! AI uses this math to determine which words are related.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Prompt Engineering Guide | Interactive guide | https://www.promptingguide.ai |
| DALL-E Prompt Book | PDF guide | https://pitch.com/v/DALL-E-prompt-book-v1-tmd33y |
| Learn Prompting — Beginner | Interactive course | https://learnprompting.org/docs/intro |
| Distance Formula — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/geometry/hs-geo-analytic-geometry/hs-geo-distance-and-midpoints/v/distance-formula |
| Word Embeddings Explained — StatQuest | Video (15 min) | https://www.youtube.com/watch?v=viZrOnJclY0 |

---

### Lesson 6: Behind the Image Tools

Not all image generators are the same. Understanding the differences helps you choose the right tool and understand the tradeoffs.

**The big three:**

| Tool | Type | Key Difference |
|---|---|---|
| Stable Diffusion | Open source | You can download it, modify it, run it locally. Full control. |
| DALL-E | Closed (OpenAI) | Polished, easy to use, but you can't see how it works inside. |
| Midjourney | Closed (Discord-based) | Strongest aesthetic quality, but least transparent. |

**What is a LoRA?**

LoRA (Low-Rank Adaptation) is a lightweight way to teach an existing model a new style or character. Instead of retraining the entire model (billions of parameters), LoRA adds a small adapter (~1-10 million parameters) that nudges the model in a new direction.

Think of it like this: the base model is a professional artist who can paint anything. A LoRA is like giving that artist a reference sheet: "Here's what this specific character looks like from 5 angles." The artist's core skills don't change — they just learn one new thing.

**Math Connection (ML1 — Foundational):**

When you generate an image "in the style of watercolor AND oil painting," the AI **averages** the numerical representations of both styles.

*Worked example:*
- Watercolor style might be represented as the number 3
- Oil painting style might be represented as the number 7
- A 50/50 blend = (3 + 7) / 2 = **5** — a hybrid style

```python
# Style blending is just weighted averaging
watercolor = 3
oil_painting = 7

# Equal blend (50/50)
blend_50_50 = (watercolor + oil_painting) / 2
print(f"Equal blend: {blend_50_50}")  # → 5.0

# 70% watercolor, 30% oil
blend_70_30 = 0.7 * watercolor + 0.3 * oil_painting
print(f"70% watercolor: {blend_70_30}")  # → 4.2

# 30% watercolor, 70% oil
blend_30_70 = 0.3 * watercolor + 0.7 * oil_painting
print(f"70% oil: {blend_30_70}")  # → 5.8
```

**Math Connection (ML2 — Algebra & Functions):**

This is a **weighted average**: result = w₁ × style₁ + w₂ × style₂, where w₁ + w₂ = 1.

The CFG scale and style weight sliders in AI tools are literally these weights. When you move a slider from 0.3 to 0.7, you're changing the coefficients in a weighted sum. In real AI systems, this operates on vectors with hundreds of dimensions, but the math is identical.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Stable Diffusion — Getting Started | Open source tool | https://stability.ai |
| LoRA Training Explained — Aitrepreneur | Video (20 min) | https://www.youtube.com/watch?v=70H03cv57-o |
| Google Teachable Machine | Interactive demo | https://teachablemachine.withgoogle.com |
| Hugging Face Diffusion Course — Unit 2 | Interactive course | https://huggingface.co/learn/diffusion-course |
| Weighted Averages — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/statistics-probability/summarizing-quantitative-data/mean-median-basics/v/statistics-intro-mean-median-and-mode |

**Week 2 Project:** Create a 10-image visual story on a topic you care about. Write a 1-page reflection: what prompts worked, what didn't, and why you think certain words had more effect than others.

---

