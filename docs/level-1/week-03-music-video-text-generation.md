## Week 3: Music, Video & Text Generation

### Lesson 7: How AI Makes Music

Sound is a wave — a physical vibration of air molecules. A microphone captures these vibrations as a sequence of numbers (amplitude values sampled thousands of times per second). AI music generation learns patterns in these number sequences and generates new ones.

**How sound is represented digitally:**
- **Waveform**: amplitude (loudness) over time. CD-quality audio samples 44,100 numbers per second.
- **Spectrogram**: a visual representation showing which frequencies are present at each moment. Like a heat map of sound.

**How AI music generators work:** Models like Suno learn from millions of songs. They generate new audio that follows learned patterns — chord progressions, rhythmic structures, melodic contours — while being genuinely new.

**Math Connection (ML1 — Foundational):**

Musical pitch is directly related to frequency (vibrations per second, measured in Hz):
- A4 note = 440 Hz (440 vibrations per second)
- A5 (one octave up) = 880 Hz (exactly double!)
- A3 (one octave down) = 220 Hz (exactly half!)

Each octave is a **doubling** — the same exponential pattern from Lesson 2.

```python
# Musical notes follow powers of 2
base_frequency = 440  # A4 in Hz

for octave in range(-3, 4):
    freq = base_frequency * (2 ** octave)
    note_name = f"A{4 + octave}"
    print(f"{note_name}: {freq:>6.0f} Hz")

# Output:
# A1:    55 Hz
# A2:   110 Hz
# A3:   220 Hz
# A4:   440 Hz
# A5:   880 Hz
# A6:  1760 Hz
# A7:  3520 Hz
```

**Math Connection (ML2 — Algebra & Functions):**

Sound waves are modeled using the **sine function**: y = A × sin(2π × f × t)

Where: A = amplitude (volume), f = frequency (pitch), t = time

A musical chord is literally **adding sine waves together**:

```python
import numpy as np

# Generate 1 second of audio at 44100 samples/sec
t = np.linspace(0, 1, 44100)

# Individual notes (A major chord: A4, C#5, E5)
A4  = np.sin(2 * np.pi * 440 * t)   # A4 = 440 Hz
Cs5 = np.sin(2 * np.pi * 554 * t)   # C#5 = 554 Hz
E5  = np.sin(2 * np.pi * 659 * t)   # E5 = 659 Hz

# A chord = sum of waves!
chord = A4 + Cs5 + E5

print(f"Single note has {len(A4)} samples")
print(f"Chord is just element-wise addition of {3} waves")
print(f"First 5 values of A4: {A4[:5].round(4)}")
print(f"First 5 values of chord: {chord[:5].round(4)}")
```

This is **Fourier's insight**: any complex sound can be decomposed into a sum of simple sine waves. AI music models learn these patterns.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Suno AI — Music Generation | Free tool | https://suno.ai |
| How Sound Works — SmarterEveryDay | Video (8 min) | https://www.youtube.com/watch?v=px3oVGXr4mo |
| Seeing Music — Explained Visually | Interactive | https://musiclab.chromeexperiments.com/spectrogram |
| Chrome Music Lab | Interactive demos | https://musiclab.chromeexperiments.com |
| Sine Waves & Sound — Khan Academy | Interactive lesson | https://www.khanacademy.org/science/physics/mechanical-waves-and-sound/sound-topic/v/production-of-sound |
| Desmos Graphing Calculator | Free tool | https://www.desmos.com/calculator |

---

### Lesson 8: Video Generation — Why It's So Hard

A video is a sequence of images (frames) displayed rapidly. At 30 frames per second, your brain perceives smooth motion. Generating video is exponentially harder than generating images because every frame must be consistent with the previous one.

**The temporal consistency problem:**

When generating a single image, the AI only needs to make that image look good. With video, it must ensure:
- A person's face looks the same in frame 1 and frame 300
- Objects that move follow physically plausible paths
- Lighting stays consistent
- New content (background that wasn't visible before) appears naturally

This is why early AI videos had "melting faces" and teleporting objects — each frame was generated somewhat independently.

**Math Connection (ML1 — Foundational):**

A 10-second video at 30 fps = 300 individual images.

*Worked example — scale of computation:*
- One image: ~10 billion multiplications
- One 10-second video: 300 × 10 billion = 3 trillion multiplications
- One minute of video: 1,800 × 10 billion = 18 trillion multiplications

Even for a GPU doing 100 trillion operations per second, that's significant!

```python
# The math of video scale
fps = 30
duration_seconds = 10
frames = fps * duration_seconds
ops_per_image = 10_000_000_000  # 10 billion

total_ops = frames * ops_per_image
print(f"Frames: {frames}")
print(f"Total operations: {total_ops:,.0f}")
print(f"That's {total_ops / 1e12:.1f} trillion operations")

# GPU speed: 100 trillion ops/second
gpu_speed = 100e12
time_seconds = total_ops / gpu_speed
print(f"Time on one GPU: {time_seconds:.1f} seconds")
```

**Math Connection (ML2 — Algebra & Functions):**

Each frame is a function of the previous one: frame(t) must be "close to" frame(t-1). In math terms, the **rate of change** between frames must be bounded.

If an object moves 5 pixels per frame at 30 fps, it moves 150 pixels per second. This is **velocity** — change in position over time. The AI must learn physically realistic velocities for all objects in the scene.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| RunwayML — AI Video Tools | Free tier available | https://runwayml.com |
| How AI Video Generation Works — Two Minute Papers | Video (10 min) | https://www.youtube.com/watch?v=HK6y8DAPN_0 |
| What is Frame Rate? — Techquickie | Video (5 min) | https://www.youtube.com/watch?v=TAKGFBRL51I |
| Sequences — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/algebra/x2f8bb11595b61c86:sequences |
| How Video Works — Computerphile | Video (10 min) | https://www.youtube.com/watch?v=3EpKS4e-mEc |

---

### Lesson 9: Text Generation & How LLMs Work

Large Language Models (LLMs) like ChatGPT and Claude generate text through a deceptively simple process: **predict the next word, one at a time**.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 700 290" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="llm-arrow" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#64748b"/>
        </marker>
        <marker id="llm-arrow-feedback" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#f59e0b"/>
        </marker>
        <style>
          .llm-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .llm-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .llm-box { fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.5; }
          .llm-box-blue { fill: #dbeafe; stroke: #93c5fd; stroke-width: 1.5; }
          .llm-box-green { fill: #d1fae5; stroke: #6ee7b7; stroke-width: 1.5; }
          .llm-box-purple { fill: #ede9fe; stroke: #c4b5fd; stroke-width: 1.5; }
          .llm-box-orange { fill: #ffedd5; stroke: #fdba74; stroke-width: 1.5; }
          @media (prefers-color-scheme: dark) {
            .llm-label { fill: #94a3b8;         .llm-title { fill: #e2e8f0; }
        .llm-box { fill: #e2e8f0; }
      }
            .llm-title { fill: #e2e8f0; }
            .llm-box { fill: #1e293b; stroke: #475569; }
            .llm-box-blue { fill: #1e3a5f; stroke: #3b82f6; }
            .llm-box-green { fill: #064e3b; stroke: #10b981; }
            .llm-box-purple { fill: #2e1065; stroke: #8b5cf6; }
            .llm-box-orange { fill: #431407; stroke: #f59e0b; }
                  .llm-box { fill: #e2e8f0; }
      }
        </style>
      </defs>

      <rect width="700" height="290" fill="white"/>

      <!-- Title -->
      <text x="350" y="25" text-anchor="middle" class="llm-title">LLM Token Prediction (Autoregressive)</text>

      <!-- Step 1: Input tokens -->
      <rect x="20" y="60" width="110" height="50" rx="6" class="llm-box-blue"/>
      <text x="75" y="81" text-anchor="middle" class="llm-label" font-weight="bold" font-size="11px">Input Tokens</text>
      <text x="75" y="98" text-anchor="middle" class="llm-label" font-size="10px">"The cat sat"</text>

      <!-- Arrow 1->2 -->
      <line x1="130" y1="85" x2="168" y2="85" stroke="#64748b" stroke-width="1.5" marker-end="url(#llm-arrow)"/>

      <!-- Step 2: Tokenize -->
      <rect x="170" y="60" width="110" height="50" rx="6" class="llm-box"/>
      <text x="225" y="81" text-anchor="middle" class="llm-label" font-weight="bold" font-size="11px">Tokenize</text>
      <text x="225" y="98" text-anchor="middle" class="llm-label" font-size="10px">[The][cat][sat]</text>

      <!-- Arrow 2->3 -->
      <line x1="280" y1="85" x2="318" y2="85" stroke="#64748b" stroke-width="1.5" marker-end="url(#llm-arrow)"/>

      <!-- Step 3: LLM (transformer) -->
      <rect x="320" y="55" width="110" height="60" rx="6" class="llm-box-purple"/>
      <text x="375" y="76" text-anchor="middle" class="llm-label" font-weight="bold" font-size="11px">LLM</text>
      <text x="375" y="92" text-anchor="middle" class="llm-label" font-size="10px">(Transformer)</text>
      <text x="375" y="107" text-anchor="middle" class="llm-label" font-size="10px">Attention + MLP</text>

      <!-- Arrow 3->4 -->
      <line x1="430" y1="85" x2="468" y2="85" stroke="#64748b" stroke-width="1.5" marker-end="url(#llm-arrow)"/>

      <!-- Step 4: Logits / Probabilities -->
      <rect x="470" y="55" width="110" height="60" rx="6" class="llm-box-green"/>
      <text x="525" y="76" text-anchor="middle" class="llm-label" font-weight="bold" font-size="11px">Probabilities</text>
      <text x="525" y="92" text-anchor="middle" class="llm-label" font-size="10px">"on": 42%</text>
      <text x="525" y="107" text-anchor="middle" class="llm-label" font-size="10px">"the": 18% ...</text>

      <!-- Arrow down from Probabilities to Select -->
      <line x1="525" y1="115" x2="525" y2="148" stroke="#64748b" stroke-width="1.5" marker-end="url(#llm-arrow)"/>

      <!-- Step 5: Select token -->
      <rect x="470" y="150" width="110" height="50" rx="6" class="llm-box-orange"/>
      <text x="525" y="171" text-anchor="middle" class="llm-label" font-weight="bold" font-size="11px">Select Token</text>
      <text x="525" y="188" text-anchor="middle" class="llm-label" font-size="10px">→ "on"</text>

      <!-- Output label -->
      <text x="525" y="220" text-anchor="middle" class="llm-label" font-size="10px" fill="#d97706">Output token</text>

      <!-- Feedback loop arrow:
           Start: bottom of "Select Token" box (525, 200)
           Go down: (525, 255)
           Go left: (75, 255)
           Go up: (75, 112)
           Arrow points up into Input Tokens box -->
      <polyline
        points="525,200 525,255 75,255 75,112"
        fill="none"
        stroke="#f59e0b" stroke-width="2" stroke-dasharray="7,4"
        marker-end="url(#llm-arrow-feedback)"/>

      <!-- Feedback loop label -->
      <text x="300" y="272" text-anchor="middle" class="llm-label" font-size="11px" fill="#d97706">Feedback: append token, predict next</text>
    </svg>
<div class="diagram-caption">Figure: Figure: LLM generates text by predicting one token at a time and feeding output back as input</div>
</div>

**How it works:**

Given the text "The cat sat on the", the model calculates a probability for every word in its vocabulary (~50,000 words):
- "mat": 35%
- "floor": 25%
- "chair": 15%
- "table": 10%
- "roof": 5%
- "moon": 0.1%
- ... (thousands more with tiny probabilities)

It picks one word (say "mat"), appends it, and then predicts the next word given "The cat sat on the mat". This process repeats token by token until the response is complete.

**Temperature controls randomness:**
- **Temperature = 0**: always pick the most likely word → boring, repetitive text
- **Temperature = 0.7**: usually pick likely words, occasionally surprise → natural, creative text
- **Temperature = 1.5**: frequently pick unlikely words → wild, sometimes nonsensical text

**Math Connection (ML1 — Foundational):**

The model's output is a **probability distribution** — a list of all possible next words with their probabilities, which must sum to 100%.

*Worked example:*
```
"mat":   35%  ████████████████████
"floor": 25%  ██████████████
"chair": 15%  ████████
"table": 10%  █████
"roof":   5%  ██
"other": 10%  █████
Total:  100%
```

```python
import random

# Simulate next-word prediction
words = ["mat", "floor", "chair", "table", "roof"]
probs = [0.35,  0.25,   0.15,   0.10,   0.05]
# remaining 10% spread across other words
words.append("other")
probs.append(0.10)

print(f"Probabilities sum to: {sum(probs)}")  # Must be 1.0

# Simulate picking the next word 10 times
print("\nSampling 10 times:")
for i in range(10):
    chosen = random.choices(words, weights=probs, k=1)[0]
    print(f"  Attempt {i+1}: '{chosen}'")
```

**Math Connection (ML2 — Algebra & Functions):**

Temperature reshapes the probability distribution using the **softmax function**:

probability(word_i) = e^(score_i / T) / Σ e^(score_j / T)

Where T is temperature and scores are the model's raw outputs.

```python
import numpy as np

# Raw scores from the model (called "logits")
scores = np.array([3.5, 2.5, 1.5, 1.0, 0.5])
words = ["mat", "floor", "chair", "table", "roof"]

def softmax(scores, temperature=1.0):
    """Convert scores to probabilities with temperature."""
    scaled = scores / temperature
    exp_scores = np.exp(scaled - np.max(scaled))  # subtract max for numerical stability
    return exp_scores / exp_scores.sum()

# See how temperature changes the distribution
for temp in [0.5, 1.0, 2.0]:
    probs = softmax(scores, temperature=temp)
    print(f"\nTemperature = {temp}:")
    for word, prob in zip(words, probs):
        bar = "█" * int(prob * 40)
        print(f"  {word:6s}: {prob:.1%} {bar}")
```

Low temperature → peaked distribution (confident, repetitive). High temperature → flat distribution (random, creative). This is the same exponential function e^x from algebra!

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| How ChatGPT Works — Computerphile | Video (15 min) | https://www.youtube.com/watch?v=jkrNMKz9pWU |
| What is ChatGPT doing? — Stephen Wolfram | Article | https://writings.stephenwolfram.com/2023/02/what-is-chatgpt-doing-and-why-does-it-work |
| Let's build GPT — Andrej Karpathy | Video (2 hrs) | https://www.youtube.com/watch?v=kCc8FmEb1nY |
| Probability Basics — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/statistics-probability/probability-library |
| LLM Visualization — Brendan Bycroft | Interactive 3D | https://bbycroft.net/llm |
| DeepLearning.AI — How LLMs Work | Short course (free) | https://www.deeplearning.ai/short-courses |

**Week 3 Project:** Create a short film pitch — AI-generated poster (image gen), soundtrack sample (music gen), and script outline (text gen). All generated with AI. Present your creative choices and what surprised you.

---

