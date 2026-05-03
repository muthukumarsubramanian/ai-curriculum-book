## Week 14: Transfer Learning, Fine-Tuning & NLP

### Lesson 39: Transfer Learning — Standing on Giants' Shoulders

Training an image classifier from scratch requires millions of images and days of GPU compute. But models like ResNet were already trained on ImageNet (14 million images, 20,000 categories). They've already learned to detect edges, textures, shapes, and objects. **Transfer learning** lets you reuse this knowledge and adapt it to your specific task with as few as 50-100 examples.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 340" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="tl-arrow" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#3b82f6"/>
        </marker>
        <style>
          .tl-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .tl-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .tl-frozen { fill: #bfdbfe; stroke: #93c5fd; }
          .tl-new { fill: #bbf7d0; stroke: #6ee7b7; }
          .tl-layer-label { font-family: sans-serif; font-size: 11px; fill: #1e40af; }
          .tl-new-label { font-family: sans-serif; font-size: 11px; fill: #065f46; }
          @media (prefers-color-scheme: dark) {
            .tl-label { fill: #94a3b8;         .tl-title { fill: #e2e8f0; }
      }
            .tl-title { fill: #e2e8f0; }
            .tl-frozen { fill: #1e3a5f; stroke: #3b82f6; }
            .tl-new { fill: #064e3b; stroke: #10b981; }
            .tl-layer-label { fill: #93c5fd; }
            .tl-new-label { fill: #6ee7b7; }
          }
        </style>
      </defs>

      <rect width="560" height="340" fill="white"/>

      <!-- Title -->
      <text x="280" y="28" text-anchor="middle" class="tl-title">Transfer Learning</text>

      <!-- LEFT PANEL: Pretrained Model -->
      <rect x="20" y="45" width="185" height="260" rx="8" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>
      <text x="112" y="68" text-anchor="middle" class="tl-title" font-size="13px">Pretrained Model</text>
      <text x="112" y="84" text-anchor="middle" class="tl-label" font-size="10px">(e.g. ImageNet weights)</text>

      <!-- Pretrained layers -->
      <rect x="35" y="95" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="112" y="115" text-anchor="middle" class="tl-layer-label">Conv Block 1</text>

      <rect x="35" y="135" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="112" y="155" text-anchor="middle" class="tl-layer-label">Conv Block 2</text>

      <rect x="35" y="175" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="112" y="195" text-anchor="middle" class="tl-layer-label">Conv Block 3</text>

      <rect x="35" y="215" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="112" y="235" text-anchor="middle" class="tl-layer-label">Dense Layer</text>

      <rect x="35" y="255" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="112" y="275" text-anchor="middle" class="tl-layer-label">Output (1000 classes)</text>

      <!-- RIGHT PANEL: Fine-tuned Model -->
      <rect x="355" y="45" width="185" height="260" rx="8" fill="#f0fdf4" stroke="#a7f3d0" stroke-width="1.5"/>
      <text x="447" y="68" text-anchor="middle" class="tl-title" font-size="13px">Fine-tuned Model</text>
      <text x="447" y="84" text-anchor="middle" class="tl-label" font-size="10px">(e.g. Medical imaging)</text>

      <!-- Frozen layers -->
      <rect x="370" y="95" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="447" y="115" text-anchor="middle" class="tl-layer-label">Conv Block 1 &#x1F512;</text>

      <rect x="370" y="135" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="447" y="155" text-anchor="middle" class="tl-layer-label">Conv Block 2 &#x1F512;</text>

      <rect x="370" y="175" width="155" height="32" rx="4" class="tl-frozen"/>
      <text x="447" y="195" text-anchor="middle" class="tl-layer-label">Conv Block 3 &#x1F512;</text>

      <!-- New layers -->
      <rect x="370" y="215" width="155" height="32" rx="4" class="tl-new"/>
      <text x="447" y="235" text-anchor="middle" class="tl-new-label">New Dense Layer &#x2728;</text>

      <rect x="370" y="255" width="155" height="32" rx="4" class="tl-new"/>
      <text x="447" y="275" text-anchor="middle" class="tl-new-label">Output (5 classes) &#x2728;</text>

      <!-- Single connecting arrow (drawn first, then scissors on top) -->
      <line x1="205" y1="175" x2="349" y2="175"
            stroke="#3b82f6" stroke-width="2.5"
            marker-end="url(#tl-arrow)"/>

      <!-- Scissors decoration placed as midpoint on the arrow -->
      <!-- White circle to "break" the arrow visually -->
      <circle cx="277" cy="175" r="18" fill="white" stroke="#e2e8f0" stroke-width="1"/>
      <!-- Scissors icon (SVG text fallback) -->
      <text x="277" y="180" text-anchor="middle" font-size="18px">&#x2702;</text>

      <!-- Labels -->
      <text x="277" y="157" text-anchor="middle" class="tl-label" font-size="10px">cut &amp; adapt</text>

      <!-- Legend row at bottom -->
      <rect x="60" y="315" width="145" height="20" rx="3" class="tl-frozen"/>
      <text x="210" y="329" class="tl-label" font-size="11px">Frozen (pretrained weights)</text>
      <rect x="310" y="315" width="145" height="20" rx="3" class="tl-new"/>
      <text x="460" y="329" class="tl-label" font-size="11px">New (trained on task)</text>
    </svg>
<div class="diagram-caption">Figure: Figure: Transfer learning reuses pretrained layers (frozen) and adds new task-specific layers</div>
</div>

**Why it works:** Neural networks learn features in a hierarchy:
- **Early layers**: detect universal features — edges, corners, color gradients. These are useful for *any* visual task.
- **Middle layers**: detect patterns — textures, shapes, repeated motifs.
- **Late layers**: detect task-specific concepts — cat ears, car wheels, tumors.

When you fine-tune, you keep the early/middle layers (universal knowledge) and retrain just the late layers (your specific task). This is dramatically more efficient than starting from scratch.

**The Transfer Learning Spectrum:**
1. **Feature extraction (frozen)**: use the pretrained model as a fixed feature extractor. Only train a new classification head on top. Fastest, needs least data.
2. **Partial fine-tuning**: freeze early layers, fine-tune late layers. Good balance of speed and customization.
3. **Full fine-tuning**: update all weights. Most powerful but needs more data and risks "catastrophic forgetting" (destroying pretrained knowledge).

**Math Connection (ML3 — Advanced):**

**Feature reuse as vector spaces:** A pretrained model maps images to points in a high-dimensional space where similar images are close together. Fine-tuning is a geometric transformation — rotating and stretching this space so that your specific classes become separable.

**Why few examples work:** The pretrained model already has a meaningful coordinate system. "Dog" images cluster in one region. Fine-tuning with 50 husky vs. 50 retriever images only needs to draw a boundary *within* the dog cluster — a much simpler problem than learning what a dog is from scratch.

**Learning rate scheduling:** Fine-tuning uses a much smaller learning rate (e.g., 1e-5 vs. 1e-3 for training from scratch). Large learning rates would destroy the carefully learned pretrained weights — like making violent adjustments to a finely tuned piano instead of gentle corrections.

```python
# Transfer learning with PyTorch (conceptual — runs on GPU)
import numpy as np

# Simulating transfer learning vs training from scratch
# In practice, you'd use torchvision.models and Hugging Face

# Scenario: classify 5 types of flowers with only 50 images each
n_classes = 5
images_per_class = 50
total_images = n_classes * images_per_class  # 250 images

# From scratch: need to learn everything
scratch_params = 25_000_000  # ResNet-50 has ~25M parameters
scratch_data_needed = "~1,000,000+ images for good performance"

# Transfer learning: only train the final layer
pretrained_features = 2048  # ResNet-50 output features
new_classifier_params = pretrained_features * n_classes + n_classes  # 2048×5 + 5 = 10,245
transfer_data_needed = "50-100 images per class"

print("=== Training from Scratch ===")
print(f"  Parameters to train: {scratch_params:,}")
print(f"  Data needed: {scratch_data_needed}")
print(f"  Training time: hours to days on GPU")

print(f"\n=== Transfer Learning ===")
print(f"  Parameters to train: {new_classifier_params:,} ({new_classifier_params/scratch_params:.4%} of full model)")
print(f"  Data needed: {transfer_data_needed}")
print(f"  Training time: minutes on GPU")

# Typical accuracy comparison with 250 images:
print(f"\nExpected accuracy with {total_images} images:")
print(f"  From scratch:     ~30-40% (not enough data)")
print(f"  Transfer learning: ~85-95% (pretrained knowledge helps)")

# In actual PyTorch code:
# import torchvision.models as models
# model = models.resnet50(pretrained=True)
# 
# # Freeze all layers
# for param in model.parameters():
#     param.requires_grad = False
# 
# # Replace final layer with your classifier
# model.fc = torch.nn.Linear(2048, n_classes)
# 
# # Only the new layer trains!
# optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Transfer Learning — CS231n Stanford | Lecture notes | https://cs231n.stanford.edu |
| Hugging Face — Fine-Tuning Tutorial | Interactive | https://huggingface.co/learn/nlp-course/chapter3 |
| Fast.ai — Practical Deep Learning (Lesson 2) | Video | https://course.fast.ai |
| Transfer Learning Explained — deeplizard | Video (8 min) | https://www.youtube.com/watch?v=yofjFQddwHE |
| PyTorch Transfer Learning Tutorial | Code tutorial | https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html |

---

### Lesson 40: Fine-Tuning NLP Models

Transfer learning applies to text just as it does to images. Models like BERT, GPT, and their smaller variants (DistilBERT, GPT-2) were pretrained on billions of words from the internet — they've learned grammar, facts, and reasoning patterns. Fine-tuning adapts this knowledge to **your specific task**: sentiment analysis, spam detection, medical text classification, or anything else.

**The fine-tuning decision:** When should you fine-tune vs. just use prompt engineering?

| Scenario | Approach | Why |
|---|---|---|
| < 100 labeled examples | Prompt engineering | Not enough data to fine-tune |
| 100 - 10K labeled examples | Fine-tune with LoRA | Efficient adaptation |
| 10K+ labeled examples | Full fine-tuning | Enough data for deep customization |
| Task requires specific format/style | Fine-tune | Prompting can't reliably enforce format |
| One-off or exploratory task | Prompt engineering | Faster to iterate |

**Tokenization — How Models Read Text:**

Models don't see words — they see **tokens**. BPE (Byte-Pair Encoding) is the most common tokenization method. It starts with individual characters and repeatedly merges the most frequent pairs:

"unhappiness" → ["un", "happi", "ness"] (3 tokens instead of 11 characters)

This is a **compression algorithm** — frequent words become single tokens while rare words are split into familiar subparts. The model can handle any word, even ones it's never seen, because it knows the subparts.

**Math Connection (ML3 — Advanced):**

**LoRA (Low-Rank Adaptation)** is the most efficient fine-tuning technique. Instead of updating all parameters (millions), it decomposes the weight update into two small matrices:

ΔW = A × B, where A is d×r and B is r×d, with r << d

*Worked example:* A layer has a 1000×1000 weight matrix (1,000,000 parameters). With LoRA rank r=8:
- A is 1000×8 = 8,000 parameters
- B is 8×1000 = 8,000 parameters
- Total: **16,000 parameters** instead of 1,000,000 — a 98.4% reduction!

This works because the **adaptation** needed for your specific task is usually **low-rank** — it doesn't require changing everything the model knows, just nudging it in a few key directions.

```python
# Fine-tuning with Hugging Face (conceptual — requires GPU)
# This is the actual workflow you'd use in Google Colab

# Step 1: Load a pretrained model (3 lines!)
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# model = AutoModelForSequenceClassification.from_pretrained(
#     "distilbert-base-uncased", num_labels=2
# )

# Step 2: Tokenization — how text becomes numbers
# Simulating BPE tokenization
def simple_tokenize(text, vocab):
    """Simplified tokenization demo."""
    tokens = []
    words = text.lower().split()
    for word in words:
        if word in vocab:
            tokens.append(vocab[word])
        else:
            # Split into subwords (simplified)
            tokens.append(vocab.get('[UNK]', 0))
    return tokens

vocab = {'the': 1, 'cat': 2, 'sat': 3, 'on': 4, 'mat': 5, 
         'dog': 6, 'ran': 7, '[UNK]': 0, '[PAD]': 8}
text = "the cat sat on the mat"
tokens = simple_tokenize(text, vocab)
print(f"Text: '{text}'")
print(f"Tokens: {tokens}")
print(f"Token count: {len(tokens)}")

# LoRA math: parameter reduction
import numpy as np

d = 1000  # original dimension
r = 8     # LoRA rank

full_params = d * d
lora_params = d * r + r * d
reduction = (1 - lora_params / full_params) * 100

print(f"\n=== LoRA Parameter Efficiency ===")
print(f"Full fine-tuning: {full_params:,} parameters")
print(f"LoRA (rank {r}):  {lora_params:,} parameters")
print(f"Reduction: {reduction:.1f}%")

# Simulate LoRA: original weight + low-rank update
W_original = np.random.randn(d, d) * 0.01  # pretrained weights
A = np.random.randn(d, r) * 0.01  # LoRA A matrix
B = np.random.randn(r, d) * 0.01  # LoRA B matrix

W_finetuned = W_original + A @ B  # adapted weights
print(f"\nOriginal W shape: {W_original.shape}")
print(f"LoRA ΔW = A({A.shape}) × B({B.shape})")
print(f"Fine-tuned W shape: {W_finetuned.shape}")

# Step 3: Training loop (in practice, use Hugging Face Trainer)
# from transformers import TrainingArguments, Trainer
# training_args = TrainingArguments(
#     output_dir="./results",
#     num_train_epochs=3,
#     per_device_train_batch_size=16,
#     learning_rate=2e-5,  # Small LR for fine-tuning!
# )
# trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
# trainer.train()
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Hugging Face NLP Course (Ch 1–3) | Interactive course | https://huggingface.co/learn/nlp-course |
| Fine-Tuning LLMs — DeepLearning.AI | Free short course | https://www.deeplearning.ai/short-courses/finetuning-large-language-models |
| LoRA Explained — Lightning AI | Blog post | https://lightning.ai/pages/community/lora-insights |
| Andrej Karpathy — Let's build GPT | Video (2 hrs) | https://www.youtube.com/watch?v=kCc8FmEb1nY |
| QLoRA Paper Explained | Video (20 min) | https://www.youtube.com/watch?v=y9PHWGOa8HA |
| Hugging Face Hub | Model repository | https://huggingface.co/models |

---

### Lesson 41: Natural Language Processing — How AI Understands Text

Computers don't understand words — they understand numbers. NLP (Natural Language Processing) is the field of converting human language into numerical representations that machines can process. The evolution of these representations tells the story of AI progress over the past decade.

**The NLP Evolution:**

**Level 1 — Bag of Words:** Count how many times each word appears. "The cat sat on the mat" → {the: 2, cat: 1, sat: 1, on: 1, mat: 1}. Simple but loses word order entirely — "dog bites man" and "man bites dog" have the same representation.

**Level 2 — TF-IDF (Term Frequency × Inverse Document Frequency):** Weight words by their importance. The word "the" appears everywhere (low importance), while "mitochondria" only appears in biology texts (high importance). TF-IDF captures this automatically.

**Level 3 — Word Embeddings (Word2Vec, GloVe):** Represent each word as a dense vector (e.g., 300 numbers) in a semantic space where similar words are close together. "King" and "queen" are nearby; "king" and "bicycle" are far apart. These vectors capture meaning, not just frequency.

**Level 4 — Transformers (BERT, GPT):** Contextualized embeddings where the same word gets different vectors depending on context. "Bank" in "river bank" vs. "bank account" gets different representations. This is the current state of the art.

**Math Connection (ML2 — Algebra & Functions):**

**TF-IDF math:**
- TF (Term Frequency) = count of word in document / total words in document
- IDF (Inverse Document Frequency) = log(total documents / documents containing word)
- TF-IDF = TF × IDF

*Worked example:* The word "neural" in a document with 200 words where "neural" appears 4 times. The corpus has 10,000 documents, and "neural" appears in 50 of them.

TF = 4/200 = 0.02
IDF = log(10,000/50) = log(200) ≈ 2.30
TF-IDF = 0.02 × 2.30 = **0.046**

For comparison, "the" might appear 15 times (TF=0.075) in 9,990 of 10,000 documents (IDF=log(1.001)≈0.0004):
TF-IDF = 0.075 × 0.0004 = **0.00003** — nearly zero because "the" carries no information.

**Math Connection (ML3 — Advanced):**

**Word2Vec and vector arithmetic:** The famous example: king - man + woman ≈ queen. This works because word embeddings encode relationships as **directions** in space. The vector from "man" to "king" (the "royalty" direction) is approximately the same as the vector from "woman" to "queen."

**Cosine similarity** measures how similar two vectors are by the angle between them:

similarity(A, B) = (A · B) / (||A|| × ||B||)

This ranges from -1 (opposite) to +1 (identical direction). It ignores magnitude (document length) and focuses on direction (topic).

```python
import numpy as np
from collections import Counter

# TF-IDF from scratch
def compute_tfidf(documents):
    """Compute TF-IDF for a collection of documents."""
    # Build vocabulary
    all_words = set()
    for doc in documents:
        all_words.update(doc.lower().split())
    vocab = sorted(all_words)
    
    n_docs = len(documents)
    
    # Document frequency: how many docs contain each word
    df = Counter()
    for doc in documents:
        words_in_doc = set(doc.lower().split())
        for word in words_in_doc:
            df[word] += 1
    
    # Compute TF-IDF for each document
    tfidf_matrix = []
    for doc in documents:
        words = doc.lower().split()
        word_counts = Counter(words)
        total = len(words)
        
        tfidf = {}
        for word in vocab:
            tf = word_counts.get(word, 0) / total
            idf = np.log(n_docs / (df[word] + 1))  # +1 to avoid division by zero
            tfidf[word] = tf * idf
        
        tfidf_matrix.append(tfidf)
    
    return tfidf_matrix, vocab

# Example documents
docs = [
    "The cat sat on the mat",
    "The dog chased the cat",
    "Neural networks learn from data",
    "Deep learning uses neural networks"
]

tfidf, vocab = compute_tfidf(docs)

# Show top TF-IDF words per document
print("Top TF-IDF words per document:")
for i, doc in enumerate(docs):
    scores = sorted(tfidf[i].items(), key=lambda x: x[1], reverse=True)
    top3 = [(w, f"{s:.3f}") for w, s in scores[:3] if s > 0]
    print(f"  Doc {i}: '{doc[:40]}...' → {top3}")
# Notice: "the" has very low TF-IDF (appears in all docs)
# "neural", "mat", "chased" have high TF-IDF (distinctive)

# Cosine similarity
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    return dot / (np.linalg.norm(a) * np.linalg.norm(b))

# Word embedding analogy: king - man + woman ≈ queen
# Using simplified 3D vectors for illustration
embeddings = {
    'king':   np.array([0.9, 0.8, 0.1]),
    'queen':  np.array([0.9, 0.1, 0.8]),
    'man':    np.array([0.1, 0.9, 0.1]),
    'woman':  np.array([0.1, 0.1, 0.9]),
}

result = embeddings['king'] - embeddings['man'] + embeddings['woman']
print(f"\nking - man + woman = {np.round(result, 2)}")
print(f"Closest to queen {embeddings['queen']}? ", end="")
sims = {w: cosine_similarity(result, v) for w, v in embeddings.items()}
print(f"Best match: {max(sims, key=sims.get)} (similarity: {max(sims.values()):.3f})")
```

**Week 14 Project:** NLP pipeline for your domain:
1. Collect or find text data in your domain (at least 500 examples)
2. Build a TF-IDF + classical ML baseline (logistic regression or random forest)
3. Fine-tune a pretrained transformer (DistilBERT or similar) using Hugging Face
4. Compare performance: classical vs. transformer
5. Deploy both on Hugging Face Spaces with a Gradio interface
6. Write a model card: what it does, training data, known limitations

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| NLP Course — Hugging Face | Interactive course | https://huggingface.co/learn/nlp-course |
| Stanford CS224N — NLP with Deep Learning | Full course (free) | https://web.stanford.edu/class/cs224n |
| TF-IDF Explained — StatQuest | Video (11 min) | https://www.youtube.com/watch?v=D2V1okCEsiE |
| Word2Vec — Computerphile | Video (15 min) | https://www.youtube.com/watch?v=ISPCjm0nJCA |
| NLP Course — Hugging Face | Free course | https://huggingface.co/learn/nlp-course |
| Gensim Word2Vec Tutorial | Code tutorial | https://radimrehurek.com/gensim/auto_examples/tutorials/run_word2vec.html |

---

