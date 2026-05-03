## Week 21–22: Transformers & Attention

### Lesson 59: The Attention Mechanism

The attention mechanism is arguably the single most important innovation in modern AI. It allows a model to dynamically focus on the most relevant parts of its input, regardless of distance. In an RNN, connecting the first word to the hundredth requires information to survive 99 sequential steps. With attention, every word can directly attend to every other word in a single operation. This is the foundation of transformers, and therefore of GPT, Claude, BERT, and every major language model.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 510" xmlns="http://www.w3.org/2000/svg" class="attn-svg" style="max-width:560px">
<defs>
  <marker id="attn-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#475569"/>
  </marker>
</defs>
<style>
  .attn-input  { fill: #dbeafe; stroke: #3b82f6; stroke-width: 2; }
  .attn-op     { fill: #fce7f3; stroke: #db2777; stroke-width: 2; }
  .attn-soft   { fill: #dcfce7; stroke: #10b981; stroke-width: 2; }
  .attn-label  { font-family: 'Inter', sans-serif; font-size: 12px; fill: #1e293b; font-weight: 500; }
  .attn-desc   { font-family: 'JetBrains Mono', monospace; font-size: 10px; fill: #475569; }
  .attn-arrow  { stroke: #475569; stroke-width: 2; fill: none; marker-end: url(#attn-arrowhead); }
  .attn-formula-box { fill: #fafafa; stroke: #94a3b8; stroke-width: 1; }
  @media (prefers-color-scheme: dark) {
    .attn-label { fill: #e2e8f0;         .attn-desc { fill: #94a3b8; }
        .attn-formula-box { fill: #e2e8f0; }
      }
    .attn-desc  { fill: #cbd5e1; }
    .attn-formula-box { fill: #1e293b; stroke: #475569; }
          .attn-formula-box { fill: #e2e8f0; }
      }
</style>

<text x="280" y="22" class="attn-label" font-size="14" font-weight="600" text-anchor="middle">Scaled Dot-Product Attention</text>

<!-- Q, K, V input boxes (top row) -->
<rect x="60"  y="45" width="60" height="36" rx="4" class="attn-input"/>
<text x="90"  y="68" class="attn-label" text-anchor="middle">Q</text>

<rect x="240" y="45" width="60" height="36" rx="4" class="attn-input"/>
<text x="270" y="68" class="attn-label" text-anchor="middle">K</text>

<rect x="420" y="45" width="60" height="36" rx="4" class="attn-input"/>
<text x="450" y="68" class="attn-label" text-anchor="middle">V</text>

<!-- Labels below Q K V -->
<text x="90"  y="96" class="attn-desc" text-anchor="middle">Query</text>
<text x="270" y="96" class="attn-desc" text-anchor="middle">Key</text>
<text x="450" y="96" class="attn-desc" text-anchor="middle">Value</text>

<!-- Q×Kᵀ dot product box -->
<rect x="145" y="140" width="110" height="36" rx="4" class="attn-op"/>
<text x="200" y="158" class="attn-label" text-anchor="middle" font-size="11">MatMul (Q·Kᵀ)</text>
<text x="200" y="172" class="attn-desc" text-anchor="middle">dot product</text>

<!-- Arrows: Q → MatMul, K → MatMul -->
<line x1="90"  y1="81" x2="90"  y2="155" class="attn-arrow"/>
<path d="M 90 155 L 143 155" class="attn-arrow"/>
<line x1="270" y1="81" x2="270" y2="155" class="attn-arrow"/>
<path d="M 270 155 L 257 155" class="attn-arrow"/>

<!-- Scale box -->
<rect x="145" y="210" width="110" height="36" rx="4" class="attn-op"/>
<text x="200" y="228" class="attn-label" text-anchor="middle" font-size="11">Scale (÷√dₖ)</text>
<text x="200" y="244" class="attn-desc" text-anchor="middle">normalise</text>

<!-- Arrow: MatMul → Scale -->
<line x1="200" y1="176" x2="200" y2="208" class="attn-arrow"/>

<!-- Softmax box -->
<rect x="145" y="280" width="110" height="36" rx="4" class="attn-soft"/>
<text x="200" y="298" class="attn-label" text-anchor="middle" font-size="11">Softmax</text>
<text x="200" y="314" class="attn-desc" text-anchor="middle">attention weights</text>

<!-- Arrow: Scale → Softmax -->
<line x1="200" y1="246" x2="200" y2="278" class="attn-arrow"/>

<!-- ×V (weighted sum) box -->
<rect x="145" y="350" width="110" height="36" rx="4" class="attn-op"/>
<text x="200" y="368" class="attn-label" text-anchor="middle" font-size="11">MatMul (×V)</text>
<text x="200" y="384" class="attn-desc" text-anchor="middle">weighted sum</text>

<!-- Arrow: Softmax → ×V -->
<line x1="200" y1="316" x2="200" y2="348" class="attn-arrow"/>

<!-- V arrow: goes down to the right of the main flow, then left to ×V -->
<path d="M 450 81 L 450 368 L 257 368" class="attn-arrow"/>

<!-- Output box -->
<rect x="145" y="418" width="110" height="36" rx="4" fill="#dcfce7" stroke="#10b981" stroke-width="2"/>
<text x="200" y="441" class="attn-label" text-anchor="middle" font-size="11">Output</text>

<!-- Arrow: ×V → Output -->
<line x1="200" y1="386" x2="200" y2="416" class="attn-arrow"/>

<!-- Formula box (now inside extended viewBox) -->
<rect x="20" y="462" width="520" height="38" rx="4" class="attn-formula-box"/>
<text x="280" y="478" class="attn-label" font-size="12" font-weight="600" text-anchor="middle">Formula:</text>
<text x="280" y="494" class="attn-desc" text-anchor="middle">Attention(Q, K, V) = softmax( Q·Kᵀ / √dₖ ) · V</text>
</svg>
<div class="diagram-caption">Figure: Figure: Scaled dot-product attention mechanism — the core operation inside each attention head</div>
</div>

**The Database Analogy**

Think of attention as a soft database lookup:
- **Query (Q)**: what you're looking for — "I need information about the subject"
- **Keys (K)**: labels on stored items — each word's "description" of what information it holds
- **Values (V)**: the actual information stored at each position

Attention computes how well each query matches each key, then returns a weighted combination of the values.

**Scaled Dot-Product Attention**

The complete formula:

Attention(Q, K, V) = softmax(QKᵀ / √dₖ) × V

Four steps, each with clear purpose:

1. **Compute similarities**: QKᵀ — dot product of the query with every key. High dot product = high relevance.
2. **Scale**: divide by √dₖ — prevents dot products from growing too large (variance stabilization).
3. **Normalize**: softmax converts raw scores into weights that sum to 1 (a probability distribution over positions).
4. **Aggregate**: multiply weights by values — the output is a weighted combination of all values.

**Worked Example — Attention with 3 Tokens:**

Let dₖ = 2. Three tokens with:

Q = [[1, 0], [0, 1], [1, 1]]  (3 queries)
K = [[1, 0], [0, 1], [0.5, 0.5]]  (3 keys)
V = [[10, 0], [0, 10], [5, 5]]  (3 values)

Step 1 — QKᵀ:
[[1×1+0×0, 1×0+0×1, 1×0.5+0×0.5],   = [[1.0, 0.0, 0.5],
 [0×1+1×0, 0×0+1×1, 0×0.5+1×0.5],      [0.0, 1.0, 0.5],
 [1×1+1×0, 1×0+1×1, 1×0.5+1×0.5]]      [1.0, 1.0, 1.0]]

Step 2 — Scale by √2 ≈ 1.414:
[[0.707, 0.000, 0.354],
 [0.000, 0.707, 0.354],
 [0.707, 0.707, 0.707]]

Step 3 — Softmax (row-wise):
Row 1: [0.456, 0.225, 0.320]  — token 1 attends mostly to itself
Row 2: [0.225, 0.456, 0.320]  — token 2 attends mostly to itself
Row 3: [0.333, 0.333, 0.333]  — token 3 attends equally to all

Step 4 — Multiply by V:
Output row 1: 0.456×[10,0] + 0.225×[0,10] + 0.320×[5,5] = [6.16, 3.85]
Output row 2: 0.225×[10,0] + 0.456×[0,10] + 0.320×[5,5] = [3.85, 6.16]
Output row 3: 0.333×[10,0] + 0.333×[0,10] + 0.333×[5,5] = [5.00, 5.00]

**Why √dₖ Scaling?**

Without scaling, if dₖ = 512, the dot products are on the order of 512 (assuming unit-variance inputs). Softmax of such large values produces a nearly one-hot distribution — almost all weight goes to a single token, losing the ability to attend to multiple relevant positions. Dividing by √512 ≈ 22.6 brings values back to a reasonable range where softmax produces smooth, informative weights.

**Attention as Weighted Average**

The output is Σᵢ αᵢ**v**ᵢ where αᵢ are attention weights (non-negative, sum to 1). This is a **convex combination** — the output vector lies within the convex hull of the value vectors. The attention weights determine *how much* of each value contributes to the output.

```python
import numpy as np
import matplotlib.pyplot as plt

def scaled_dot_product_attention(Q, K, V):
    """Compute scaled dot-product attention from scratch."""
    d_k = K.shape[-1]

    # Step 1: Compute similarity scores
    scores = Q @ K.T    # (n_queries, n_keys)

    # Step 2: Scale
    scores = scores / np.sqrt(d_k)

    # Step 3: Softmax (row-wise)
    exp_scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attention_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

    # Step 4: Weighted sum of values
    output = attention_weights @ V

    return output, attention_weights

# Example with 3 tokens
Q = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
K = np.array([[1, 0], [0, 1], [0.5, 0.5]], dtype=float)
V = np.array([[10, 0], [0, 10], [5, 5]], dtype=float)

output, weights = scaled_dot_product_attention(Q, K, V)

print("Attention weights:")
print(weights.round(3))
print("\nOutput:")
print(output.round(2))

# Visualize attention weights as a heatmap
tokens = ['Token 1', 'Token 2', 'Token 3']
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(weights, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(3)); ax.set_xticklabels(tokens)
ax.set_yticks(range(3)); ax.set_yticklabels(tokens)
ax.set_xlabel('Key (attending to)'); ax.set_ylabel('Query (from)')
for i in range(3):
    for j in range(3):
        ax.text(j, i, f'{weights[i,j]:.3f}', ha='center', va='center')
plt.title('Attention Weights')
plt.colorbar(im)
plt.tight_layout()
plt.savefig("attention_weights.png", dpi=100)
plt.show()

# Temperature effect on attention
print("\n=== Temperature Effect ===")
raw_scores = np.array([2.0, 1.0, 0.5, 0.1])
for T in [0.1, 0.5, 1.0, 2.0, 5.0]:
    scaled = raw_scores / T
    probs = np.exp(scaled) / np.exp(scaled).sum()
    print(f"T={T:.1f}: {probs.round(3)} (entropy: {-np.sum(probs * np.log(probs+1e-8)):.3f})")

# Self-attention in a sentence (simulated word embeddings)
print("\n=== Self-Attention on a Sentence ===")
words = ["The", "cat", "sat", "on", "the", "mat"]
np.random.seed(42)
embeddings = np.random.randn(6, 8)  # 6 words, 8-dim embeddings

# Learned projection matrices (in practice, these are learned)
W_Q = np.random.randn(8, 4) * 0.5
W_K = np.random.randn(8, 4) * 0.5
W_V = np.random.randn(8, 4) * 0.5

Q = embeddings @ W_Q
K = embeddings @ W_K
V = embeddings @ W_V

output, weights = scaled_dot_product_attention(Q, K, V)
print("Which words does 'cat' (token 1) attend to most?")
top_indices = np.argsort(weights[1])[::-1]
for idx in top_indices:
    print(f"  {words[idx]}: {weights[1, idx]:.3f}")
```

**Math Connections (ML3–ML4):**
- ML3: Dot product as similarity measure; softmax as normalization to probabilities; weighted average as combining multiple sources
- ML4: Variance stabilization via √dₖ scaling; softmax temperature and its connection to LLM generation; convex combinations and the geometry of attention outputs; computational complexity O(n²d)

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Attention — 3Blue1Brown (Transformers) | Video (26 min) | https://www.youtube.com/watch?v=eMlx5fFNoYc |
| Illustrated Transformer — Jay Alammar | Blog (classic) | https://jalammar.github.io/illustrated-transformer |
| Attention Is All You Need (original paper) | Paper | https://arxiv.org/abs/1706.03762 |
| The Annotated Transformer | Code + math | https://nlp.seas.harvard.edu/annotated-transformer |
| Attention Mechanism — StatQuest | Video (17 min) | https://www.youtube.com/watch?v=PSs6nxngL6k |
| Stanford CS224N — Attention & Transformers | Lecture | https://web.stanford.edu/class/cs224n |

---

### Lesson 60: Multi-Head Attention & The Full Transformer

A single attention head can only learn one type of relationship at a time. Multi-head attention runs multiple attention operations in parallel, each with different learned projections, so the model can simultaneously capture syntactic relationships ("subject→verb"), semantic relationships ("king→queen"), positional patterns ("next word"), and more. This lesson assembles the complete transformer architecture: multi-head attention, positional encoding, residual connections, layer normalization, and feed-forward networks — the architecture behind GPT, BERT, Claude, and virtually every modern AI system.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 400" xmlns="http://www.w3.org/2000/svg" class="tf-svg" style="max-width:560px">
<defs>
  <marker id="tf-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#475569"/>
  </marker>
  <marker id="tf-arrowhead-skip" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
    <polygon points="0 0, 10 3, 0 6" fill="#f59e0b"/>
  </marker>
</defs>
<style>
  .tf-block { fill: #dbeafe; stroke: #3b82f6; stroke-width: 2; }
  .tf-norm  { fill: #dcfce7; stroke: #10b981; stroke-width: 2; }
  .tf-label { font-family: 'Inter', sans-serif; font-size: 12px; fill: #1e293b; font-weight: 500; }
  .tf-desc  { font-family: 'JetBrains Mono', monospace; font-size: 10px; fill: #475569; }
  .tf-arrow { stroke: #475569; stroke-width: 2; fill: none; marker-end: url(#tf-arrowhead); }
  .tf-skip  { stroke: #f59e0b; stroke-width: 2; stroke-dasharray: 5,3; fill: none; marker-end: url(#tf-arrowhead-skip); }
  .tf-plus  { font-family: 'Inter', sans-serif; font-size: 14px; fill: #92400e; font-weight: 700; }
  @media (prefers-color-scheme: dark) {
    .tf-label { fill: #e2e8f0;         .tf-desc { fill: #94a3b8; }
      }
    .tf-desc  { fill: #cbd5e1; }
    .tf-plus  { fill: #fde68a; }
  }
</style>

<text x="280" y="22" class="tf-label" font-size="14" font-weight="600" text-anchor="middle">Transformer Encoder Block</text>

<!-- Input box -->
<rect x="190" y="340" width="140" height="36" rx="4" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.5"/>
<text x="260" y="363" class="tf-label" text-anchor="middle" font-size="11">Input Embeddings</text>

<!-- Arrow: Input → MHA -->
<line x1="260" y1="340" x2="260" y2="307" class="tf-arrow"/>

<!-- Multi-Head Attention -->
<rect x="165" y="258" width="190" height="46" rx="4" class="tf-block"/>
<text x="260" y="280" class="tf-label" text-anchor="middle">Multi-Head Attention</text>
<text x="260" y="296" class="tf-desc" text-anchor="middle">Q · Kᵀ / √dₖ → Softmax → · V</text>

<!-- Arrow: MHA → Add&Norm 1 -->
<line x1="260" y1="258" x2="260" y2="237" class="tf-arrow"/>

<!-- Add & Norm 1 row -->
<!-- Plus circle -->
<circle cx="230" cy="222" r="12" fill="#fef3c7" stroke="#f59e0b" stroke-width="2"/>
<text x="230" y="227" text-anchor="middle" class="tf-plus">+</text>
<!-- Norm box -->
<rect x="248" y="210" width="80" height="24" rx="4" class="tf-norm"/>
<text x="288" y="227" class="tf-label" text-anchor="middle" font-size="11">Add &amp; Norm</text>

<!-- Skip connection from Input to Add&Norm 1 -->
<path d="M 370 358 L 400 358 L 400 222 L 244 222" class="tf-skip"/>

<!-- Arrow: Add&Norm 1 → FFN (from norm box) -->
<line x1="288" y1="210" x2="288" y2="187" class="tf-arrow"/>
<!-- Also connect plus circle top to FFN via line to 260 -->
<line x1="260" y1="210" x2="260" y2="187" class="tf-arrow"/>

<!-- Feed Forward -->
<rect x="165" y="144" width="190" height="46" rx="4" class="tf-block" fill="#ede9fe" stroke="#7c3aed"/>
<text x="260" y="166" class="tf-label" text-anchor="middle">Feed Forward</text>
<text x="260" y="182" class="tf-desc" text-anchor="middle">Linear → ReLU → Linear</text>

<!-- Arrow: FFN → Add&Norm 2 -->
<line x1="260" y1="144" x2="260" y2="123" class="tf-arrow"/>

<!-- Add & Norm 2 row -->
<circle cx="230" cy="108" r="12" fill="#fef3c7" stroke="#f59e0b" stroke-width="2"/>
<text x="230" y="113" text-anchor="middle" class="tf-plus">+</text>
<rect x="248" y="96" width="80" height="24" rx="4" class="tf-norm"/>
<text x="288" y="113" class="tf-label" text-anchor="middle" font-size="11">Add &amp; Norm</text>

<!-- Skip connection from Add&Norm 1 to Add&Norm 2 -->
<path d="M 165 170 L 140 170 L 140 108 L 218 108" class="tf-skip"/>

<!-- Arrow: Add&Norm 2 → Output -->
<line x1="288" y1="96" x2="288" y2="73" class="tf-arrow"/>
<line x1="260" y1="96" x2="260" y2="73" class="tf-arrow"/>

<!-- Output box -->
<rect x="190" y="38" width="140" height="36" rx="4" fill="#dcfce7" stroke="#10b981" stroke-width="2"/>
<text x="260" y="61" class="tf-label" text-anchor="middle" font-size="11">Encoder Output</text>

<!-- Legend -->
<rect x="20" y="390" width="0" height="0" fill="none"/>
<!-- Inline legend inside remaining space — place it to the right -->
<rect x="430" y="144" width="115" height="110" fill="#eff6ff" stroke="#3b82f6" stroke-width="1" rx="4"/>
<text x="440" y="162" class="tf-label" font-size="11" font-weight="600">Legend:</text>
<line x1="440" y1="168" x2="538" y2="168" stroke="#cbd5e1" stroke-width="0.5"/>
<rect x="440" y="176" width="10" height="10" fill="#dbeafe" stroke="#3b82f6" stroke-width="1"/>
<text x="456" y="185" class="tf-desc">Attention/FFN</text>
<rect x="440" y="194" width="10" height="10" fill="#dcfce7" stroke="#10b981" stroke-width="1"/>
<text x="456" y="203" class="tf-desc">Add &amp; Norm</text>
<!-- skip legend -->
<line x1="440" y1="218" x2="455" y2="218" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,2"/>
<text x="460" y="222" class="tf-desc">Skip conn.</text>
<circle cx="445" cy="235" r="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.5"/>
<text x="445" y="239" text-anchor="middle" class="tf-plus" font-size="10">+</text>
<text x="456" y="239" class="tf-desc">Add node</text>
</svg>
<div class="diagram-caption">Figure: Figure: Transformer encoder block with multi-head attention, residual connections, and layer normalisation</div>
</div>

**Multi-Head Attention**

Instead of one large attention operation, split the input into h **heads**, each working in a lower-dimensional space:

MultiHead(Q, K, V) = Concat(head₁, head₂, …, headₕ) × W_O

where headᵢ = Attention(Q × Wᵢᵠ, K × Wᵢᴷ, V × Wᵢⱽ)

If d_model = 512 and h = 8 heads, each head works in d_k = 512/8 = 64 dimensions. Each head's projection matrices (Wᵢᵠ, Wᵢᴷ, Wᵢⱽ) are learned — the network discovers what types of relationships each head should specialize in.

**Positional Encoding — Giving Order to Parallel Processing**

Transformers process all tokens simultaneously — they have no inherent notion of word order. Without positional encoding, "dog bites man" and "man bites dog" would be identical. Sinusoidal positional encoding creates a unique "fingerprint" for each position:

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Each dimension oscillates at a different frequency. The key mathematical property: PE(pos+k) can be expressed as a linear function of PE(pos), which means the model can learn relative positions — "3 words apart" — not just absolute positions.

**The Full Transformer Block**

A single transformer block consists of:

1. **Multi-Head Self-Attention** → compute attention over the input
2. **Add & LayerNorm** → residual connection + layer normalization
3. **Feed-Forward Network** → two linear layers with ReLU: FFN(x) = W₂ × ReLU(W₁x + b₁) + b₂
4. **Add & LayerNorm** → another residual connection + normalization

Stack N of these blocks (GPT-3 uses 96), and you have a transformer.

**Layer Normalization** normalizes across features for each token: LayerNorm(x) = γ × (x − μ)/σ + β, where μ and σ are computed per-token, and γ, β are learnable. This keeps activations in a stable range throughout training.

**Three Transformer Variants:**
- **Encoder-only** (BERT): processes the full input bidirectionally. Used for classification, NER, understanding tasks.
- **Decoder-only** (GPT, Claude): processes tokens left-to-right with causal masking. Used for text generation.
- **Encoder-decoder** (T5, original Transformer): encoder understands input, decoder generates output. Used for translation, summarization.

```python
import numpy as np
import torch
import torch.nn as nn
import math

# ========================================
# TRANSFORMER BLOCK FROM SCRATCH
# ========================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch, seq_len, _ = x.shape

        # Project and split into heads: (batch, seq, d_model) → (batch, heads, seq, d_k)
        Q = self.W_Q(x).view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = attn_weights @ V

        # Concat heads and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.W_O(attn_output), attn_weights

class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Multi-head attention + residual + norm
        attn_out, weights = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward + residual + norm
        ff_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, weights

# Positional encoding
def positional_encoding(max_len, d_model):
    pe = np.zeros((max_len, d_model))
    position = np.arange(max_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe

# Demo: run a transformer block
d_model = 64
block = TransformerBlock(d_model=d_model, n_heads=4, d_ff=256)
x = torch.randn(1, 10, d_model)  # batch=1, seq_len=10

# Add positional encoding
pe = torch.tensor(positional_encoding(10, d_model), dtype=torch.float32).unsqueeze(0)
x = x + pe

# Causal mask for decoder (lower triangular)
causal_mask = torch.tril(torch.ones(10, 10)).unsqueeze(0).unsqueeze(0)

output, attn_weights = block(x, mask=causal_mask)
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Attention weights shape: {attn_weights.shape}")  # (1, 4, 10, 10) — 4 heads

# Visualize positional encoding
import matplotlib.pyplot as plt
pe_vis = positional_encoding(50, d_model)
plt.figure(figsize=(10, 4))
plt.imshow(pe_vis.T, aspect='auto', cmap='coolwarm')
plt.xlabel('Position'); plt.ylabel('Dimension')
plt.title('Sinusoidal Positional Encoding')
plt.colorbar()
plt.tight_layout()
plt.savefig("positional_encoding.png", dpi=100)
plt.show()

# Parameter counting
total = sum(p.numel() for p in block.parameters())
print(f"Transformer block parameters: {total:,}")
# GPT-3: 96 blocks × d_model=12288 → ~175B parameters
```

**Math Connections (ML3–ML4):**
- ML3: Splitting attention into multiple parallel heads; sinusoidal functions creating unique position patterns
- ML4: Projection matrices as dimensionality reduction per head; sinusoidal encoding enabling relative position learning via linear transformations; residual connections as identity + residual decomposition; layer normalization as per-token standardization

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Transformers — 3Blue1Brown | Video series | https://www.youtube.com/watch?v=wjZofJX0v4M |
| Illustrated GPT-2 — Jay Alammar | Blog | https://jalammar.github.io/illustrated-gpt2 |
| Positional Encoding — Amirhossein Kazemnejad | Blog | https://kazemnejad.com/blog/transformer_architecture_positional_encoding |
| The Annotated Transformer | Code + math | https://nlp.seas.harvard.edu/annotated-transformer |
| nanoGPT — Andrej Karpathy | Code repository | https://github.com/karpathy/nanoGPT |
| Harvard CS197 — AI Research Experiences | Course materials | https://www.cs197.seas.harvard.edu |

---

### Lesson 61: Reading a Research Paper

The ability to read, understand, and critically evaluate research papers is what separates someone who *uses* AI from someone who can *advance* it. Research papers are where new ideas are born — every technique you've learned in this curriculum was first described in a paper. This lesson teaches you a systematic approach to reading ML papers, using the landmark "Attention Is All You Need" (Vaswani et al., 2017) as your first paper.

**A Strategy for Reading ML Papers**

Don't read a paper front-to-back like a novel. Use this multi-pass strategy:

**Pass 1 — The 5-Minute Overview (5 min):** Read the title, abstract, and conclusion. Look at all figures and tables. You should now know: what problem does this solve, and what are the main results?

**Pass 2 — The Architecture Pass (30 min):** Read the introduction and methods section carefully. For each equation, ask: what are the inputs, what are the outputs, and why is this the right operation? Skip proofs on first read. Mark anything you don't understand.

**Pass 3 — The Critical Pass (30 min):** Read the experiments and results. What baselines did they compare against? Are the comparisons fair? What are the limitations? What did they *not* try? Read the related work section to understand where this fits in the research landscape.

**Applying This to "Attention Is All You Need"**

Key questions to answer:
1. **Problem**: Machine translation was dominated by RNN-based seq2seq models with attention. What were their limitations? (Sequential processing → slow training)
2. **Novelty**: What was new? (Entirely removing recurrence, using only attention — a radical simplification)
3. **Architecture**: Can you draw the full transformer from memory? (Encoder stack + decoder stack, each block = multi-head attention + FFN + residual + layer norm)
4. **Results**: How did it compare to previous state-of-the-art? (New SOTA on WMT translation, trained in a fraction of the time)
5. **Limitations**: What didn't work well? (Fixed context window, quadratic complexity in sequence length)

**Computational Complexity — Why It Matters**

Understanding complexity helps you predict what will and won't scale:

| Architecture | Complexity per Layer | Sequential Operations |
|---|---|---|
| Self-Attention | O(n²·d) | O(1) |
| RNN | O(n·d²) | O(n) |
| CNN (kernel k) | O(k·n·d²) | O(log_k(n)) |

For self-attention, the n² term means doubling sequence length quadruples computation. This is why context windows were initially small (512 tokens) and why research into efficient attention (Linformer, Flash Attention, sparse attention) is so active.

**Parameter Counting — Understanding Scale**

A transformer with L layers and d_model dimensions has approximately:

Total params ≈ 12 × L × d² (excluding embeddings)

This comes from: each layer has 4 attention matrices (Wᵠ, Wᴷ, Wⱽ, W_O) each of size d×d (= 4d²), plus a 2-layer FFN with hidden size 4d (= 8d²), totaling 12d² per layer.

**Worked Example — GPT-3 Parameter Count:**
L = 96 layers, d_model = 12,288
Params ≈ 12 × 96 × 12,288² = 12 × 96 × 150,994,944 ≈ 174 billion

Each parameter is a 16-bit float (2 bytes), so the model weights alone require ~350 GB. Training requires storing gradients and optimizer states — roughly 16 bytes per parameter, totaling ~2.8 TB of GPU memory.

```python
import numpy as np

# Parameter counting for transformers
def count_transformer_params(n_layers, d_model, n_heads, vocab_size, max_seq_len):
    """Estimate transformer parameters."""
    d_ff = 4 * d_model  # standard feed-forward hidden size

    # Per layer:
    attn_params = 4 * d_model * d_model    # W_Q, W_K, W_V, W_O (each d×d)
    ffn_params = 2 * d_model * d_ff        # two linear layers
    norm_params = 4 * d_model              # 2 layer norms × (gamma + beta)
    layer_total = attn_params + ffn_params + norm_params

    # Embeddings
    token_embed = vocab_size * d_model
    pos_embed = max_seq_len * d_model

    # Output head (often tied with token embedding)
    output_head = vocab_size * d_model

    total = n_layers * layer_total + token_embed + pos_embed + output_head
    return {
        'per_layer': layer_total,
        'all_layers': n_layers * layer_total,
        'embeddings': token_embed + pos_embed,
        'output_head': output_head,
        'total': total
    }

# GPT-2 (124M)
gpt2_small = count_transformer_params(
    n_layers=12, d_model=768, n_heads=12,
    vocab_size=50257, max_seq_len=1024
)
print("=== GPT-2 Small ===")
for k, v in gpt2_small.items():
    print(f"  {k}: {v:,.0f} ({v/1e6:.1f}M)")

# GPT-3 (175B)
gpt3 = count_transformer_params(
    n_layers=96, d_model=12288, n_heads=96,
    vocab_size=50257, max_seq_len=2048
)
print("\n=== GPT-3 ===")
for k, v in gpt3.items():
    print(f"  {k}: {v:,.0f} ({v/1e9:.1f}B)")

# Complexity analysis: attention vs RNN
print("\n=== Computational Complexity ===")
for seq_len in [128, 512, 2048, 8192, 32768]:
    d = 512
    attention_ops = seq_len ** 2 * d
    rnn_ops = seq_len * d ** 2
    ratio = attention_ops / rnn_ops
    faster = "Attention" if ratio < 1 else "RNN"
    print(f"  seq_len={seq_len:>5}: attention={attention_ops:.1e}, "
          f"rnn={rnn_ops:.1e}, ratio={ratio:.2f} ({faster} wins)")

# Memory estimation
print("\n=== Memory Requirements ===")
for name, params in [("GPT-2 Small", 124e6), ("GPT-2 Large", 774e6),
                      ("GPT-3", 175e9), ("Llama 70B", 70e9)]:
    fp16_gb = params * 2 / 1e9       # 2 bytes per param (FP16)
    train_gb = params * 16 / 1e9     # ~16 bytes per param (weights + grads + optimizer)
    print(f"  {name}: inference={fp16_gb:.1f} GB, training={train_gb:.1f} GB")
```

**Math Connections (ML3–ML4):**
- ML3: Reading tables and comparing results; understanding what "state-of-the-art" means
- ML4: Big-O complexity analysis for attention, RNN, and CNN architectures; parameter counting from architecture specifications; memory estimation for training vs. inference

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Attention Is All You Need | Paper | https://arxiv.org/abs/1706.03762 |
| How to Read ML Papers — Andrew Ng | Video (15 min) | https://www.youtube.com/watch?v=733m6qBH-jI |
| Yannic Kilcher — Paper Explanations | YouTube channel | https://www.youtube.com/c/YannicKilcher |
| Papers With Code | Research tracker | https://paperswithcode.com |
| Two Minute Papers | YouTube channel | https://www.youtube.com/@TwoMinutePapers |
| Semantic Scholar — Connected Papers | Research exploration | https://www.connectedpapers.com |

---

### Lesson 62: Tokenization & Building a Tiny Language Model

This is the culmination of everything you've learned. You will build a complete language model from scratch: a tokenizer that converts text to numbers, an embedding layer that converts numbers to vectors, transformer blocks that process those vectors with attention, and an output head that predicts the next token. By the end, you'll have a model that generates coherent (if imperfect) text — and you'll understand every component.

**Tokenization — Converting Text to Numbers**

A language model doesn't see text — it sees sequences of integers. A **tokenizer** converts text to token IDs and back. There are three main approaches:

**Character-level:** Each character is a token. "hello" → [104, 101, 108, 108, 111]. Tiny vocabulary (~256), but sequences are very long — each word takes 4-6 tokens.

**Word-level:** Each word is a token. "hello world" → [4521, 8903]. Short sequences, but huge vocabulary (100K+), and unseen words break the system.

**Subword (BPE — Byte Pair Encoding):** The sweet spot. Start with characters, then repeatedly merge the most frequent pair. After training: "tokenization" might become ["token", "ization"] — common words are single tokens, rare words are broken into pieces. GPT uses ~50K subword tokens.

**Worked Example — BPE Training:**

Corpus: "aaabdaaabac"
Initial vocabulary: {a, b, c, d}

Iteration 1: Most frequent pair = "aa" (appears 4 times) → merge into "Z"
"ZabdZabac" → vocab: {a, b, c, d, Z=aa}

Iteration 2: Most frequent pair = "Za" and "ab" (tied at 2 each) → merge "ab" into "Y"
"ZYdZYac" → vocab: {a, b, c, d, Z=aa, Y=ab}

Iteration 3: Most frequent pair = "ZY" (appears 2 times) → merge into "X"
"XdXac" → vocab: {a, b, c, d, Z=aa, Y=ab, X=aab}

**The Embedding Layer — From IDs to Vectors**

An embedding matrix E has shape (vocab_size × d_model). Token ID 42 simply looks up row 42 of E. This is a learned representation — during training, each token's embedding vector is adjusted so that semantically similar tokens end up with similar vectors. The lookup is equivalent to multiplying by a one-hot vector: if x = [0, 0, …, 1, …, 0] (1 at position 42), then x × E = row 42 of E.

**The Full Forward Pass**

The complete math of a decoder-only language model:

1. **Embed**: x = E[token_ids] + PE[positions] — token embedding + positional encoding
2. **Transform** (repeat N times): x = x + MultiHeadAttention(LayerNorm(x)), then x = x + MLP(LayerNorm(x))
3. **Project**: logits = x @ W_out — project d_model dimensions back to vocab_size
4. **Sample**: probs = softmax(logits / T), next_token ~ probs

**Causal Masking:** In a decoder, token i can only attend to tokens 1…i (not future tokens). This is implemented by setting attention scores for future positions to −∞ before softmax. Since softmax(−∞) = 0, those positions contribute zero weight.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ========================================
# COMPLETE TINY LANGUAGE MODEL (nanoGPT-style)
# ========================================

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=4,
                 max_seq_len=128, d_ff=256):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        # Token + positional embeddings
        tok_emb = self.token_embedding(idx)                          # (B, T, d_model)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, d_model)
        x = tok_emb + pos_emb

        # Causal mask (lower triangular)
        mask = torch.tril(torch.ones(T, T, device=idx.device)).unsqueeze(0).unsqueeze(0)

        # Transformer blocks
        for block in self.blocks:
            x, _ = block(x, mask)

        x = self.ln_final(x)
        logits = self.output_head(x)  # (B, T, vocab_size)
        return logits

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            # Crop to max sequence length
            idx_cond = idx[:, -self.max_seq_len:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature       # last token's logits
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx

# Reuse TransformerBlock from Lesson 60 (same class)
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        # Self-attention
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        attn_out = self.W_O((weights @ V).transpose(1, 2).contiguous().view(B, T, C))
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, weights

# ========================================
# TRAIN ON SHAKESPEARE (character-level)
# ========================================

# Load text (use any text file you have)
text = "To be, or not to be, that is the question. " * 200  # placeholder
chars = sorted(set(text))
vocab_size = len(chars)
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}

# Encode/decode
encode = lambda s: [char_to_idx[c] for c in s]
decode = lambda l: ''.join([idx_to_char[i] for i in l])

# Prepare data
data = torch.tensor(encode(text), dtype=torch.long)
seq_len = 64

# Create model
model = TinyGPT(vocab_size=vocab_size, d_model=64, n_heads=4, n_layers=4, max_seq_len=seq_len)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {params:,}")

# Training loop
for step in range(100):
    # Random batch
    ix = torch.randint(0, len(data) - seq_len - 1, (32,))
    x = torch.stack([data[i:i+seq_len] for i in ix])
    y = torch.stack([data[i+1:i+seq_len+1] for i in ix])

    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 25 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")

# Generate text
model.eval()
start = torch.tensor([encode("To be")], dtype=torch.long)
generated = model.generate(start, max_new_tokens=100, temperature=0.8)
print(f"\nGenerated text:\n{decode(generated[0].tolist())}")
```

**Math Connections (ML3–ML4):**
- ML3: Tokenization as encoding; vocabulary as a finite set; sampling from probability distributions
- ML4: Embedding lookup as matrix multiplication with one-hot vectors; causal masking via −∞ before softmax; temperature scaling of logits; the complete chain from text → tokens → embeddings → attention → logits → probabilities → generated text

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Let's Build GPT — Andrej Karpathy | Video (2 hrs) | https://www.youtube.com/watch?v=kCc8FmEb1nY |
| nanoGPT Repository | Code | https://github.com/karpathy/nanoGPT |
| makemore — Andrej Karpathy | Video series | https://www.youtube.com/watch?v=PaCmpygFfXo |
| Tokenization — Andrej Karpathy | Video (2 hrs) | https://www.youtube.com/watch?v=zduSFxRajkE |
| minGPT — Karpathy | Code | https://github.com/karpathy/minGPT |
| The Annotated Transformer | Code + math | https://nlp.seas.harvard.edu/annotated-transformer |

---

### Lesson 63: Scaling Laws, RLHF & What Comes Next

This final lesson takes you to the frontier of AI research. You'll learn why scaling — training bigger models on more data with more compute — produces predictably better results, following precise mathematical laws. You'll understand how raw language models are aligned with human values through RLHF (Reinforcement Learning from Human Feedback) and Constitutional AI. And you'll survey the research frontiers that are shaping the next generation of AI systems.

**Scaling Laws — Predictable Improvement**

One of the most surprising discoveries in modern AI is that model performance follows precise **power laws**:

Loss ∝ N^(−α_N) (model size)
Loss ∝ D^(−α_D) (dataset size)  
Loss ∝ C^(−α_C) (compute budget)

where α values are small positive constants (≈ 0.05–0.1). This means: 10× more compute → predictably lower loss. These are the same power laws that appear throughout physics — Kepler's laws, gravity, radiation. On a log-log plot, power laws appear as straight lines, making them easy to extrapolate.

**Worked Example — Chinchilla Scaling:**

The Chinchilla paper (Hoffmann et al., 2022) showed that for a given compute budget C, there's an optimal balance between model size N and dataset size D:

N_opt ∝ C^0.5 and D_opt ∝ C^0.5

This means you should scale model size and data size equally. GPT-3 (175B params, 300B tokens) was **undertrained** by this rule — Chinchilla (70B params, 1.4T tokens) achieved better performance with the same compute by using a smaller model trained on more data.

For a compute budget of 10²¹ FLOPs:
- Chinchilla-optimal model: ~67B parameters, ~1.4T tokens
- Previous approach (Kaplan): ~200B parameters, ~200B tokens (too few tokens!)

**RLHF — Aligning Models with Human Values**

A pre-trained language model predicts the next token — it doesn't inherently try to be helpful, honest, or harmless. RLHF adds a second training phase:

**Step 1 — Supervised Fine-Tuning (SFT):** Train on examples of good assistant behavior (human-written responses).

**Step 2 — Reward Model Training:** Show human raters pairs of model responses. They choose which is better. Train a reward model R(response) to predict human preferences.

**Step 3 — RL Optimization:** Use the reward model to fine-tune the language model. The objective:

maximize E[R(response)] − β × KL(π ‖ π_ref)

The first term pushes the model toward high-reward responses. The **KL divergence** term prevents the model from straying too far from its pre-trained behavior (π_ref). Without this constraint, the model would find degenerate "reward hacks" — outputs that score high with the reward model but are actually nonsensical.

**KL divergence** measures how different two probability distributions are:

KL(P ‖ Q) = Σ P(x) × log(P(x) / Q(x))

KL is always ≥ 0, and equals 0 only when P = Q. The β parameter controls the strength of this constraint — higher β keeps the model closer to its original behavior.

**Constitutional AI (Anthropic's Approach)**

Instead of relying entirely on human raters, Constitutional AI uses the model itself to evaluate and revise its outputs, guided by a set of written principles (a "constitution"). The model generates a response, critiques it according to the principles, revises it, and this process generates training data for the reward model. This scales alignment beyond the bottleneck of human annotation.

**Research Frontiers**

- **Mixture of Experts (MoE):** Instead of activating all parameters for every input, route each token to a subset of "expert" sub-networks. A 1T parameter MoE model might only activate 100B parameters per token, achieving large-model quality at small-model cost.
- **State Space Models (Mamba):** An alternative to transformers with O(n) complexity instead of O(n²), processing sequences linearly in length. Competitive with transformers on many tasks.
- **Multimodal Models:** Models that process text, images, audio, and video in a unified architecture — understanding and generating across modalities.
- **Test-Time Compute:** Spending more compute during inference (chain-of-thought, self-verification, search) to improve individual responses rather than just scaling training.

```python
import numpy as np
import matplotlib.pyplot as plt

# ========================================
# SCALING LAWS VISUALIZATION
# ========================================

# Simulated scaling law: Loss = a * C^(-alpha) + irreducible_loss
def scaling_law(compute, a=10.0, alpha=0.05, irreducible=1.5):
    return a * compute ** (-alpha) + irreducible

compute_range = np.logspace(15, 25, 100)  # 10^15 to 10^25 FLOPs
losses = scaling_law(compute_range)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Linear scale — hard to see the pattern
ax1.plot(compute_range, losses, 'b-', linewidth=2)
ax1.set_xlabel('Compute (FLOPs)'); ax1.set_ylabel('Loss')
ax1.set_title('Scaling Law (Linear Scale)')

# Log-log scale — straight line!
ax2.loglog(compute_range, losses, 'b-', linewidth=2)
ax2.set_xlabel('Compute (FLOPs)'); ax2.set_ylabel('Loss')
ax2.set_title('Scaling Law (Log-Log Scale)')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("scaling_laws.png", dpi=100)
plt.show()

# Chinchilla optimal allocation
print("=== Chinchilla Optimal Model/Data Sizing ===")
for log_compute in [19, 20, 21, 22, 23, 24]:
    C = 10 ** log_compute
    # Approximate Chinchilla: N ∝ C^0.5, D ∝ C^0.5
    # With calibration: N ≈ 0.0062 * C^0.5, D ≈ 0.27 * C^0.5
    N_opt = int(0.0062 * C ** 0.5)
    D_opt = int(0.27 * C ** 0.5)
    print(f"  Compute=10^{log_compute}: optimal model={N_opt/1e9:.1f}B params, "
          f"data={D_opt/1e9:.0f}B tokens")

# ========================================
# KL DIVERGENCE
# ========================================

def kl_divergence(p, q):
    """KL(P || Q) — how different Q is from P."""
    # Add small epsilon to avoid log(0)
    p = np.array(p) + 1e-10
    q = np.array(q) + 1e-10
    return np.sum(p * np.log(p / q))

# Example: comparing probability distributions
p_original = [0.2, 0.3, 0.5]    # original model
q_similar   = [0.22, 0.28, 0.5]  # slightly shifted
q_different = [0.5, 0.4, 0.1]    # very different
q_extreme   = [0.01, 0.01, 0.98] # extreme shift

print("\n=== KL Divergence Examples ===")
print(f"KL(original || similar):   {kl_divergence(p_original, q_similar):.4f}")
print(f"KL(original || different): {kl_divergence(p_original, q_different):.4f}")
print(f"KL(original || extreme):   {kl_divergence(p_original, q_extreme):.4f}")

# ========================================
# RLHF REWARD MODEL (simplified)
# ========================================

print("\n=== Simplified RLHF Reward Training ===")

# Simulate: human prefers response A over B
# Reward model learns from preference pairs
# Bradley-Terry model: P(A > B) = sigmoid(R(A) - R(B))
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Simulated rewards (higher = better response)
rewards_A = np.array([3.5, 2.1, 4.0, 1.2, 3.8])  # chosen responses
rewards_B = np.array([1.2, 1.8, 2.5, 0.5, 2.0])   # rejected responses

# Probability that A is preferred
probs = sigmoid(rewards_A - rewards_B)
print(f"P(A preferred): {probs.round(3)}")

# RLHF objective: maximize reward while staying close to reference
beta = 0.1  # KL penalty strength
reward_term = np.mean(rewards_A)
kl_penalty = beta * kl_divergence(p_original, q_similar)
rlhf_objective = reward_term - kl_penalty
print(f"\nReward: {reward_term:.3f}")
print(f"KL penalty (β={beta}): {kl_penalty:.4f}")
print(f"RLHF objective: {rlhf_objective:.3f}")

# Emergent abilities visualization
print("\n=== Emergent Abilities (simulated) ===")
model_sizes = [0.1, 1, 10, 50, 100, 500]  # billions of parameters
# Some tasks show smooth scaling
smooth_task = [10, 25, 45, 60, 72, 85]  # accuracy %
# Others show sudden emergence
emergent_task = [0, 0, 2, 5, 78, 92]  # accuracy %

for size, smooth, emerge in zip(model_sizes, smooth_task, emergent_task):
    print(f"  {size:>5.1f}B params: smooth_task={smooth}%, emergent_task={emerge}%")
```

**Math Connections (ML3–ML4):**
- ML3: Power laws as straight lines on log-log plots; comparing model performance across scales
- ML4: Power law exponents and extrapolation; KL divergence as a measure of distribution difference; the RLHF optimization objective combining reward maximization with distributional constraints; phase transitions and emergent behavior

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Scaling Laws for Neural LMs — Paper | Paper | https://arxiv.org/abs/2001.08361 |
| RLHF Explained — Hugging Face | Blog | https://huggingface.co/blog/rlhf |
| Constitutional AI — Anthropic | Paper | https://arxiv.org/abs/2212.08073 |
| State of GPT — Andrej Karpathy | Video (60 min) | https://www.youtube.com/watch?v=bZQun8Y4L2A |
| Mixture of Experts — Explained | Video (15 min) | https://www.youtube.com/watch?v=mwO6v4BlgZQ |
| AI Safety Fundamentals | Free course | https://aisafetyfundamentals.com |

**Weeks 21–22 Project:** Build a tiny language model:
1. Implement a transformer-based language model from scratch (following nanoGPT)
2. Train on a text corpus of your choice (at least 1MB of text)
3. Generate coherent text — show samples at different temperatures
4. Draw a complete architecture diagram — every component, every dimension
5. Write a "mini paper": problem statement, architecture, training details, results, limitations
6. Present with a deep dive into the attention mechanism — show attention visualizations from your trained model

---

