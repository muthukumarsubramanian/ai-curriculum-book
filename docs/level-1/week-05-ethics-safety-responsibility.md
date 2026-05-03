## Week 5: Ethics, Safety & Responsibility

### Lesson 13: Who Made This — Authorship & Copyright

When an AI creates an image, a song, or a piece of writing, who owns it? The human who wrote the prompt? The company that built the model? The artists whose work was in the training data? Right now, there is no clear legal answer.

**Key cases shaping the debate:**
- **Getty Images vs. Stability AI**: Getty sued because Stable Diffusion was trained on Getty's copyrighted photos. Some generated images even had traces of the Getty watermark.
- **NY Times vs. OpenAI**: The Times claims ChatGPT can reproduce near-exact copies of their articles, which it learned from during training.
- **Music industry**: labels argue that AI music trained on copyrighted songs is derivative work.

**The core tension:** Human artists learn by studying other artists' work too. But there's a scale difference — a human studies hundreds of works over a lifetime, while AI ingests millions in days. Does the same principle apply at radically different scales?

**Math Connection (ML1 — Foundational):**

*Worked example on scale:*
- A human painter references maybe 500 paintings in their career
- Stable Diffusion trained on ~2.3 billion images
- That's 2,300,000,000 / 500 = **4.6 million times** more references

If an AI output is influenced by each training image equally, each image's contribution is: 1 / 2,300,000,000 = 0.000000043% influence. Is that "copying"? What if certain images have 10% influence? Where's the line? This is a genuinely hard problem where math meets law.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| AI and Copyright — Vox Explained | Video (10 min) | https://www.youtube.com/watch?v=VB-0FMdMiDs |
| Creative Commons — What It Is | Guide | https://creativecommons.org/about |
| AI Ethics Course — Kaggle | Free micro-course | https://www.kaggle.com/learn/intro-to-ai-ethics |
| AI Ethics — MIT Media Lab | Reading list | https://www.media.mit.edu/projects/ai-ethics-for-middle-school/overview/ |

---

### Lesson 14: Bias — When AI Discriminates

AI systems can perpetuate and even amplify human biases. This happens because models learn from historical data, and history contains systemic biases. The model doesn't know what's "fair" — it just finds patterns in the data it's given.

**Real-world cases:**
- **COMPAS** (criminal justice): predicted recidivism rates were wrong more often for Black defendants than White defendants
- **Amazon hiring tool**: trained on past hiring decisions (mostly male hires), it penalized resumes containing the word "women's"
- **Facial recognition**: accuracy gap of 0.8% error for light-skinned males vs. 34.7% error for dark-skinned females (Gender Shades study)

**Why this happens mathematically:**

The model learns the patterns that **are** in the data, not the patterns that **should be**. If historical data shows "most doctors are male," the model learns P(male | doctor) > P(female | doctor) — even though this reflects historical discrimination, not inherent truth.

**Math Connection (ML1 — Foundational):**

*Worked example:*
Your training data for "doctor" images: 80 male, 20 female.

```python
# The model learns the proportions in the data
male_doctors = 80
female_doctors = 20
total = male_doctors + female_doctors

p_male = male_doctors / total
p_female = female_doctors / total

print(f"P(male | doctor) = {p_male:.0%}")    # 80%
print(f"P(female | doctor) = {p_female:.0%}")  # 20%

# The model will associate "doctor" with "male" 4x more strongly
# Not because it's true, but because that's what the DATA shows
```

**Math Connection (ML2 — Algebra & Functions):**

**Conditional probability** makes this precise: P(A|B) = P(A and B) / P(B)

If the historical data shows different arrest rates by race, the model learns these conditional probabilities as "features." But correlation in data ≠ causation in reality.

**Bayes' theorem** shows how prior beliefs (data) update predictions: P(guilty|evidence) depends on P(guilty) before seeing the evidence. If the prior is biased, the posterior will be too — garbage in, garbage out, even with perfect math.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Algorithmic Bias — CrashCourse AI | Video (11 min) | https://www.youtube.com/watch?v=gV0_raKR2UQ |
| AI Fairness — Google PAIR | Interactive | https://pair.withgoogle.com/explorables/measuring-fairness |
| Gender Shades Project — Joy Buolamwini | Video (TED, 9 min) | https://www.youtube.com/watch?v=UG_X_7g63rY |
| Responsible AI — Microsoft Learn | Free course | https://learn.microsoft.com/en-us/training/paths/responsible-ai-business-principles |
| Conditional Probability — Khan Academy | Interactive lesson | https://www.khanacademy.org/math/statistics-probability/probability-library/conditional-probability-independence/v/calculating-conditional-probability |

---

### Lesson 15: Deepfakes, Safety & Looking Ahead

A **deepfake** is AI-generated or AI-manipulated media — typically a video of someone saying or doing something they never actually did. The technology uses neural networks to map one person's face onto another's body, or to synthesize someone's voice from a few seconds of audio.

**Why detection keeps losing:** Detection is fundamentally harder than generation. A generator only needs to fool a viewer. A detector needs to catch every possible manipulation technique, including future techniques it hasn't seen. This is an **asymmetric arms race**.

**Real harm:**
- Political deepfakes used to spread misinformation during elections
- Non-consensual intimate imagery generated without victims' knowledge
- Voice cloning used in financial scams ("Hi mom, I'm in trouble, please wire money")

**Technical solutions:**
- **C2PA (Content Provenance)**: a standard that embeds cryptographic signatures in media at creation time, creating a verifiable chain of custody
- **Watermarking**: embedding imperceptible signals in AI-generated content that detectors can find

**Math Connection (ML1 — Foundational):**

Even "accurate" detection fails at scale.

*Worked example:*
- Deepfake detector accuracy: 95% (sounds great!)
- Videos checked: 1,000,000
- Real deepfakes in the set: 100 (1 in 10,000)

```python
total_videos = 1_000_000
real_deepfakes = 100
real_normal = total_videos - real_deepfakes
accuracy = 0.95

# Correctly caught deepfakes
true_positives = int(real_deepfakes * accuracy)  # 95

# Falsely flagged normal videos (5% error rate)
false_positives = int(real_normal * (1 - accuracy))  # 49,995

print(f"True deepfakes caught: {true_positives}")
print(f"Normal videos falsely flagged: {false_positives:,}")
print(f"\nFor every real deepfake caught, {false_positives // true_positives}"
      f" innocent videos are wrongly flagged!")
# → For every 1 real catch, ~526 false alarms
```

**Math Connection (ML2 — Algebra & Functions):**

This is the **base rate problem** (Bayes' theorem in action):
- **Precision** = TP / (TP + FP) = 95 / (95 + 49,995) = 0.19% — only 0.19% of flagged videos are actual deepfakes!
- When the base rate is low (rare events), even good detectors produce overwhelming false positives

This same math applies to medical testing, airport security, and spam filtering. It's one of the most practically useful statistical concepts.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| How Deepfakes Are Made — Vox | Video (7 min) | https://www.youtube.com/watch?v=gLoI9hAX9dw |
| AI Safety Fundamentals — BlueDot Impact | Free course | https://aisafetyfundamentals.com |
| Content Authenticity Initiative (C2PA) | Reference | https://contentauthenticity.org |
| Alignment Forum — Intro Readings | Reading list | https://www.alignmentforum.org |
| False Positives Explained — StatQuest | Video (11 min) | https://www.youtube.com/watch?v=vP06aMoz4v8 |
| Base Rate Fallacy — Khan Academy | Interactive lesson | https://www.khanacademy.org/partner-content/wi-phi/wiphi-critical-thinking/wiphi-fundamentals/v/the-base-rate-fallacy |

**Week 5 Project:** Choose any AI system you've used or heard about. Write a **harm audit**:
1. Who built it? On what data?
2. Who benefits? Who could be harmed?
3. What safeguards exist? What's missing?
4. Include at least 2 math-based arguments (using probability, proportions, or scale)

Present your audit to the group as a 5-minute pitch, as if you're advising the company that built it.

---

