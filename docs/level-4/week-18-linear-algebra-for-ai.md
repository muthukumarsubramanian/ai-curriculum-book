## Week 18: Linear Algebra for AI

### Lesson 51: Vectors — The Language of AI

Everything in AI is a vector. When a language model processes the word "king," it doesn't see letters — it sees a list of 300 or more numbers like [0.23, −0.81, 0.14, …]. When a recommendation engine compares two movies, it compares vectors. When an image classifier looks at a photo, it converts pixels into vectors. Mastering vectors means mastering the universal language that every AI system speaks.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 400" style="max-width:560px" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="vec-arrow-blue" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#3b82f6"/>
        </marker>
        <marker id="vec-arrow-green" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#10b981"/>
        </marker>
        <marker id="vec-arrow-purple" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
          <polygon points="0 0, 10 3.5, 0 7" fill="#8b5cf6"/>
        </marker>
        <style>
          .vec-label { font-family: sans-serif; font-size: 12px; fill: #475569; }
          .vec-title { font-family: sans-serif; font-size: 14px; font-weight: bold; fill: #1e293b; }
          .vec-grid { stroke: #e2e8f0; stroke-width: 1; }
          .vec-axis { stroke: #64748b; stroke-width: 1.5; }
          @media (prefers-color-scheme: dark) {
            .vec-label { fill: #94a3b8;         .vec-title { fill: #e2e8f0; }
      }
            .vec-title { fill: #e2e8f0; }
            .vec-grid { stroke: #334155; }
            .vec-axis { stroke: #94a3b8; }
          }
        </style>
      </defs>

      <rect width="560" height="400" fill="white"/>

      <!-- Title -->
      <text x="200" y="22" text-anchor="middle" class="vec-title">Vector Addition</text>

      <!-- Grid lines every 50px (vertical), x: 80 to 380, y: 40 to 340 -->
      <!-- Vertical grid lines -->
      <line x1="130" y1="40" x2="130" y2="340" class="vec-grid"/>
      <line x1="180" y1="40" x2="180" y2="340" class="vec-grid"/>
      <line x1="230" y1="40" x2="230" y2="340" class="vec-grid"/>
      <line x1="280" y1="40" x2="280" y2="340" class="vec-grid"/>
      <line x1="330" y1="40" x2="330" y2="340" class="vec-grid"/>
      <line x1="380" y1="40" x2="380" y2="340" class="vec-grid"/>
      <!-- Horizontal grid lines -->
      <line x1="80" y1="290" x2="400" y2="290" class="vec-grid"/>
      <line x1="80" y1="240" x2="400" y2="240" class="vec-grid"/>
      <line x1="80" y1="190" x2="400" y2="190" class="vec-grid"/>
      <line x1="80" y1="140" x2="400" y2="140" class="vec-grid"/>
      <line x1="80" y1="90" x2="400" y2="90" class="vec-grid"/>
      <line x1="80" y1="40" x2="400" y2="40" class="vec-grid"/>

      <!-- Axes -->
      <line x1="80" y1="340" x2="410" y2="340" class="vec-axis"/>
      <line x1="80" y1="340" x2="80" y2="30" class="vec-axis"/>
      <!-- Axis arrowheads -->
      <polygon points="410,336 420,340 410,344" fill="#64748b"/>
      <polygon points="76,30 80,20 84,30" fill="#64748b"/>

      <!-- Axis tick labels -->
      <text x="80" y="356" text-anchor="middle" class="vec-label">0</text>
      <text x="130" y="356" text-anchor="middle" class="vec-label">1</text>
      <text x="180" y="356" text-anchor="middle" class="vec-label">2</text>
      <text x="230" y="356" text-anchor="middle" class="vec-label">3</text>
      <text x="280" y="356" text-anchor="middle" class="vec-label">4</text>
      <text x="330" y="356" text-anchor="middle" class="vec-label">5</text>
      <text x="380" y="356" text-anchor="middle" class="vec-label">6</text>

      <text x="68" y="344" text-anchor="end" class="vec-label">0</text>
      <text x="68" y="294" text-anchor="end" class="vec-label">1</text>
      <text x="68" y="244" text-anchor="end" class="vec-label">2</text>
      <text x="68" y="194" text-anchor="end" class="vec-label">3</text>
      <text x="68" y="144" text-anchor="end" class="vec-label">4</text>
      <text x="68" y="94" text-anchor="end" class="vec-label">5</text>
      <text x="68" y="44" text-anchor="end" class="vec-label">6</text>

      <!-- Axis labels -->
      <text x="245" y="378" text-anchor="middle" class="vec-label" font-size="13px">x</text>
      <text x="30" y="190" text-anchor="middle" class="vec-label" font-size="13px" transform="rotate(-90,30,190)">y</text>

      <!-- Vector a = [3,2]: origin (80,340) -> (230,240) -->
      <line x1="80" y1="340" x2="224" y2="244"
            stroke="#3b82f6" stroke-width="3"
            marker-end="url(#vec-arrow-blue)"/>
      <text x="165" y="278" class="vec-label" fill="#3b82f6" font-weight="bold" font-size="13px">a = [3,2]</text>

      <!-- Vector b = [1,3]: origin (80,340) -> (130,190) -->
      <line x1="80" y1="340" x2="126" y2="196"
            stroke="#10b981" stroke-width="3"
            marker-end="url(#vec-arrow-green)"/>
      <text x="52" y="258" class="vec-label" fill="#10b981" font-weight="bold" font-size="13px">b=[1,3]</text>

      <!-- Vector a+b = [4,5]: origin (80,340) -> (280,90) -->
      <line x1="80" y1="340" x2="274" y2="96"
            stroke="#8b5cf6" stroke-width="3" stroke-dasharray="8,4"
            marker-end="url(#vec-arrow-purple)"/>
      <text x="200" y="175" class="vec-label" fill="#8b5cf6" font-weight="bold" font-size="13px">a+b = [4,5]</text>

      <!-- Parallelogram construction lines (faint) -->
      <line x1="230" y1="240" x2="280" y2="90"
            stroke="#8b5cf6" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.45"/>
      <line x1="130" y1="190" x2="280" y2="90"
            stroke="#8b5cf6" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.45"/>

      <!-- Legend box (top right) -->
      <rect x="415" y="35" width="135" height="100" rx="7" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>
      <text x="483" y="55" text-anchor="middle" class="vec-label" font-weight="bold" font-size="12px">Legend</text>
      <!-- a -->
      <line x1="428" y1="72" x2="455" y2="72" stroke="#3b82f6" stroke-width="2.5" marker-end="url(#vec-arrow-blue)"/>
      <text x="462" y="76" class="vec-label" fill="#3b82f6" font-size="12px">a = [3,2]</text>
      <!-- b -->
      <line x1="428" y1="92" x2="455" y2="92" stroke="#10b981" stroke-width="2.5" marker-end="url(#vec-arrow-green)"/>
      <text x="462" y="96" class="vec-label" fill="#10b981" font-size="12px">b = [1,3]</text>
      <!-- a+b -->
      <line x1="428" y1="112" x2="455" y2="112" stroke="#8b5cf6" stroke-width="2.5" stroke-dasharray="6,3" marker-end="url(#vec-arrow-purple)"/>
      <text x="462" y="116" class="vec-label" fill="#8b5cf6" font-size="12px">a+b=[4,5]</text>
    </svg>
<div class="diagram-caption">Figure: Figure: Vector addition shown geometrically — tip-to-tail method and parallelogram law</div>
</div>

A **vector** is an ordered list of numbers. You can think of it two ways: as a *point* in space (a location) or as an *arrow* (a direction and magnitude). A 2D vector like **v** = [3, 4] points to the location (3, 4) in a plane, and it also represents the arrow from the origin to that point. AI works in much higher dimensions — word embeddings typically use 300 dimensions, and transformer hidden states use 768 or more — but the math is identical.

**The Dot Product — Measuring Agreement**

The dot product of two vectors tells you how much they "agree" — how much they point in the same direction:

**a** · **b** = a₁b₁ + a₂b₂ + … + aₙbₙ = Σᵢ aᵢbᵢ

**Worked Example:** Let **a** = [2, 3, 1] and **b** = [4, −1, 2].

**a** · **b** = (2)(4) + (3)(−1) + (1)(2) = 8 − 3 + 2 = 7

A positive dot product means the vectors generally point in the same direction. A negative result means they point in opposite directions. Zero means they are perpendicular — **orthogonal** — and represent completely independent concepts.

**Vector Norms — Measuring Length**

The **norm** (or magnitude) of a vector measures its length. The most common is the L2 (Euclidean) norm:

‖**v**‖₂ = √(v₁² + v₂² + … + vₙ²)

For **a** = [2, 3, 1]: ‖**a**‖₂ = √(4 + 9 + 1) = √14 ≈ 3.742

The L1 (Manhattan) norm sums absolute values instead: ‖**a**‖₁ = |2| + |3| + |1| = 6. These are the same L1 and L2 you saw in regularization — L1 regularization penalizes the L1 norm of the weight vector, pushing weights toward zero (sparsity). L2 regularization penalizes the L2 norm, keeping weights small but rarely exactly zero.

**Cosine Similarity — Direction Without Magnitude**

In AI, we often care about *what direction* a vector points, not how long it is. Cosine similarity strips out magnitude:

cos(θ) = (**a** · **b**) / (‖**a**‖₂ × ‖**b**‖₂)

**Worked Example:** Compare **a** = [2, 3, 1] and **b** = [4, −1, 2]:

- **a** · **b** = 7 (computed above)
- ‖**a**‖₂ = √14 ≈ 3.742
- ‖**b**‖₂ = √(16 + 1 + 4) = √21 ≈ 4.583
- cos(θ) = 7 / (3.742 × 4.583) ≈ 7 / 17.147 ≈ 0.408

The result ranges from −1 (opposite) through 0 (unrelated) to +1 (identical direction). A cosine similarity of 0.408 indicates moderate similarity. In word embeddings, cosine("king", "queen") might be 0.85, while cosine("king", "banana") might be 0.05.

**Vector Spaces, Basis, and Linear Independence**

A **vector space** is a set of vectors where you can add any two vectors and multiply by any scalar and stay within the set. The **span** of a set of vectors is all possible linear combinations: c₁**v**₁ + c₂**v**₂ + … + cₙ**v**ₙ. A **basis** is the smallest set of vectors whose span covers the entire space. The number of basis vectors equals the **dimension** of the space.

Vectors **v**₁, **v**₂, …, **v**ₙ are **linearly independent** if no vector can be written as a combination of the others. In neural networks, linearly independent features carry non-redundant information — the model learns more from 10 independent features than from 10 features that are copies of each other.

```python
import numpy as np

# Define vectors
a = np.array([2, 3, 1])
b = np.array([4, -1, 2])

# Dot product
dot = np.dot(a, b)
print(f"Dot product: {dot}")  # 7

# Norms
l2_a = np.linalg.norm(a)       # L2 norm
l1_a = np.linalg.norm(a, 1)    # L1 norm
print(f"L2 norm of a: {l2_a:.4f}")  # 3.7417
print(f"L1 norm of a: {l1_a:.4f}")  # 6.0000

# Cosine similarity
cos_sim = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"Cosine similarity: {cos_sim:.4f}")  # 0.4082

# Word embedding example: simulating cosine similarity
king   = np.random.randn(300)
queen  = king + np.random.randn(300) * 0.3   # similar to king
banana = np.random.randn(300)                 # unrelated

def cosine_sim(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

print(f"cos(king, queen):  {cosine_sim(king, queen):.4f}")   # ~high
print(f"cos(king, banana): {cosine_sim(king, banana):.4f}")  # ~near 0

# Orthogonality check
v1 = np.array([1, 0, 0])
v2 = np.array([0, 1, 0])
print(f"v1 · v2 = {np.dot(v1, v2)} → orthogonal!")  # 0

# Linear independence check via matrix rank
vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
print(f"Rank: {np.linalg.matrix_rank(vectors)} → 3 independent vectors")
```

**Math Connections (ML3–ML4):**
- ML3: Dot product as sum of element-wise products; Pythagorean theorem extends to n dimensions via L2 norm
- ML4: Vector spaces, linear independence, basis and dimension; norms as the foundation of regularization penalties; orthogonality in feature design

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Essence of Linear Algebra — 3Blue1Brown | Video series (16 videos) | https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab |
| Linear Algebra — Khan Academy | Full course | https://www.khanacademy.org/math/linear-algebra |
| Linear Algebra — MIT OCW (Gilbert Strang) | Full course | https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010 |
| Computational Linear Algebra — fast.ai | Video course | https://github.com/fastai/numerical-linear-algebra |
| Word Embeddings Visualized — Tensorflow | Interactive | https://projector.tensorflow.org |
| Immersive Math — Linear Algebra | Interactive textbook | https://immersivemath.com/ila/index.html |

---

### Lesson 52: Matrices — Transformations in Action

A matrix is not just a grid of numbers — it is a *transformation*. When you multiply a vector by a matrix, you transform that vector: rotating it, scaling it, projecting it, or warping it into a new shape. Every single layer of a neural network performs exactly this operation: **output = W × input + bias**. Understanding matrices means understanding what neural networks actually *do* to your data at every layer.

**Matrices as Transformations**

A 2×2 matrix transforms every point in a 2D plane. Consider the matrix:

A = [[2, 0], [0, 3]]

Multiplying any vector [x, y] by A gives [2x, 3y] — it stretches the x-axis by 2 and the y-axis by 3. A rotation matrix that rotates by angle θ looks like [[cos θ, −sin θ], [sin θ, cos θ]]. Shearing, reflection, projection — all are matrices. The key insight: *every linear transformation can be represented as a matrix, and every matrix represents a linear transformation.*

**Matrix Multiplication**

To multiply matrices A (m×n) and B (n×p), the inner dimensions must match, producing a result of size (m×p). Each entry in the result is a dot product:

C[i,j] = Σₖ A[i,k] × B[k,j]

**Worked Example:** A neural network layer with 3 inputs and 2 outputs:

W = [[0.5, −0.3, 0.8], [0.2, 0.7, −0.4]]  (2×3 weight matrix)
**x** = [1.0, 0.5, −1.0]  (input vector, 3×1)
**b** = [0.1, −0.2]  (bias vector)

**z** = W**x** + **b**:
- z₁ = (0.5)(1.0) + (−0.3)(0.5) + (0.8)(−1.0) + 0.1 = 0.5 − 0.15 − 0.8 + 0.1 = −0.35
- z₂ = (0.2)(1.0) + (0.7)(0.5) + (−0.4)(−1.0) + (−0.2) = 0.2 + 0.35 + 0.4 − 0.2 = 0.75

So **z** = [−0.35, 0.75]. This is *exactly* what happens at every dense layer in a neural network. After this, an activation function (like ReLU) is applied element-wise.

**Rank — How Much Information a Matrix Preserves**

The **rank** of a matrix is the number of linearly independent rows (or equivalently, columns). A (100×100) matrix with rank 5 maps all of 100-dimensional space into just a 5-dimensional subspace — it crushes information. This is why LoRA (Low-Rank Adaptation) works for fine-tuning: the weight *updates* during fine-tuning often have low rank, meaning the "new knowledge" lives in a small subspace. LoRA exploits this by decomposing the update as ΔW = BA where B is (d×r) and A is (r×d) with r << d.

**Inverse and Transpose**

The **inverse** A⁻¹ undoes a transformation: A⁻¹A = I (identity matrix). The normal equation for linear regression uses the inverse: **w** = (XᵀX)⁻¹Xᵀ**y**. But computing inverses costs O(n³), which is why gradient descent is preferred for large problems.

The **transpose** Aᵀ swaps rows and columns. In backpropagation, gradients flow backward by multiplying by Wᵀ — the transpose of the forward weight matrix. This is the mathematical mechanism by which a neural network distributes credit for errors back through its layers.

```python
import numpy as np
import matplotlib.pyplot as plt

# Neural network layer: matrix multiplication in action
W = np.array([[0.5, -0.3, 0.8],
              [0.2,  0.7, -0.4]])
x = np.array([1.0, 0.5, -1.0])
b = np.array([0.1, -0.2])

z = W @ x + b
print(f"Layer output: {z}")  # [-0.35, 0.75]

# Apply ReLU activation
output = np.maximum(0, z)
print(f"After ReLU: {output}")  # [0.0, 0.75]

# 2-layer forward pass
W1 = np.array([[0.5, -0.3], [0.2, 0.7], [0.8, -0.4]])  # 3x2
W2 = np.array([[0.3, -0.5, 0.6], [0.1, 0.4, -0.2]])    # 2x3
x_in = np.array([1.0, -0.5])

h = np.maximum(0, W1 @ x_in + np.array([0.1, 0.0, -0.1]))  # hidden layer
y = W2 @ h + np.array([0.0, 0.1])                            # output layer
print(f"Hidden layer: {h}")
print(f"Output layer: {y}")

# Visualize 2D transformation
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
# Create a unit square
square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]]).T

# Transformation matrix: shear + scale
M = np.array([[1.5, 0.5], [0.3, 1.2]])

transformed = M @ square

axes[0].plot(square[0], square[1], 'b-o'); axes[0].set_title("Original")
axes[0].set_xlim(-1, 3); axes[0].set_ylim(-1, 3); axes[0].set_aspect('equal')
axes[1].plot(transformed[0], transformed[1], 'r-o'); axes[1].set_title("Transformed")
axes[1].set_xlim(-1, 3); axes[1].set_ylim(-1, 3); axes[1].set_aspect('equal')
plt.suptitle(f"Matrix M = {M.tolist()}")
plt.tight_layout()
plt.savefig("matrix_transform.png", dpi=100)
plt.show()

# Rank demonstration
full_rank = np.array([[1, 2], [3, 5]])
low_rank  = np.array([[1, 2], [2, 4]])  # row 2 = 2 × row 1
print(f"Full rank matrix rank: {np.linalg.matrix_rank(full_rank)}")  # 2
print(f"Low rank matrix rank:  {np.linalg.matrix_rank(low_rank)}")   # 1

# Inverse: solving linear regression with normal equation
np.random.seed(42)
X = np.column_stack([np.ones(50), np.random.randn(50)])  # 50 samples, 1 feature + bias
y_true = X @ np.array([3.0, 1.5]) + np.random.randn(50) * 0.5
w_exact = np.linalg.inv(X.T @ X) @ X.T @ y_true
print(f"Normal equation weights: {w_exact}")  # ~[3.0, 1.5]
```

**Math Connections (ML3–ML4):**
- ML3: Matrix multiplication dimensions and mechanics; matrix-vector product as a neural network layer
- ML4: Change of basis (PCA as eigenvector basis, embeddings as learned basis); rank and its connection to LoRA; inverse and the normal equation; transpose in backpropagation

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Linear Transformations — 3Blue1Brown | Video (12 min) | https://www.youtube.com/watch?v=kYB8IZa5AuE |
| Matrix Multiplication — 3Blue1Brown | Video (10 min) | https://www.youtube.com/watch?v=XkY2DOUCWMU |
| The Annotated Transformer | Code + explanation | https://nlp.seas.harvard.edu/annotated-transformer |
| Matrix Algebra — Khan Academy | Interactive | https://www.khanacademy.org/math/linear-algebra/matrix-transformations |
| Numpy for Linear Algebra | Tutorial | https://numpy.org/doc/stable/reference/routines.linalg.html |
| Interactive Linear Algebra — Textbook | Interactive textbook | https://textbooks.math.gatech.edu/ila/ |

---

### Lesson 53: Eigenvalues, SVD & Dimensionality

Eigenvalues and eigenvectors reveal the *true nature* of a matrix — the directions along which it acts simply by stretching or compressing, without rotating. SVD (Singular Value Decomposition) generalizes this idea to *any* matrix, making it the Swiss Army knife of data science: image compression, recommendation systems, PCA, and latent semantic analysis all reduce to SVD.

**Eigenvectors and Eigenvalues**

Most vectors change direction when multiplied by a matrix. But some special vectors only get scaled — they keep pointing the same way. These are **eigenvectors**, and the scaling factor is the **eigenvalue**:

A**v** = λ**v**

The vector **v** is an eigenvector of matrix A, and λ (lambda) is its eigenvalue. If λ = 2, the matrix doubles that vector. If λ = −1, it flips it. If λ = 0, it crushes it to zero.

**Worked Example — Finding Eigenvalues of a 2×2 Matrix:**

Let A = [[4, 1], [2, 3]]. To find eigenvalues, solve det(A − λI) = 0:

det([[4−λ, 1], [2, 3−λ]]) = (4−λ)(3−λ) − (1)(2) = 0
λ² − 7λ + 12 − 2 = 0
λ² − 7λ + 10 = 0
(λ − 5)(λ − 2) = 0
λ₁ = 5, λ₂ = 2

For λ₁ = 5: (A − 5I)**v** = 0 → [[−1, 1], [2, −2]]**v** = 0 → **v**₁ = [1, 1]
For λ₂ = 2: (A − 2I)**v** = 0 → [[2, 1], [2, 1]]**v** = 0 → **v**₂ = [1, −2]

The matrix A stretches space by factor 5 along the direction [1, 1] and by factor 2 along [1, −2].

**PCA Revisited Through Eigenvalues**

In Lesson 34 you learned PCA finds the directions of maximum variance. Now you can see the math: the eigenvectors of the covariance matrix *are* the principal components, and the eigenvalues tell you how much variance each captures. A large eigenvalue means that direction carries a lot of information; a small eigenvalue means you can safely drop it.

**SVD — The Universal Decomposition**

Any matrix A (even non-square) can be decomposed as:

A = UΣVᵀ

where U is a rotation, Σ is a diagonal matrix of **singular values** (scaling factors), and Vᵀ is another rotation. Every matrix = rotate → scale → rotate. The singular values σ₁ ≥ σ₂ ≥ … ≥ 0 are always non-negative and sorted by importance.

The **Eckart-Young theorem** guarantees: the best rank-k approximation of a matrix (minimizing squared error) keeps only the top k singular values and zeros out the rest. This is *mathematically optimal* compression — you cannot do better.

**Spectral Decomposition:** If A is symmetric (like a covariance matrix), then A = QΛQᵀ where Q contains eigenvectors as columns and Λ is diagonal with eigenvalues. The covariance matrix is always symmetric, which is why PCA always works.

```python
import numpy as np
import matplotlib.pyplot as plt

# Eigenvalue computation
A = np.array([[4, 1], [2, 3]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")      # [5, 2]
print(f"Eigenvectors:\n{eigenvectors}")    # columns are eigenvectors

# Verify: A @ v = lambda * v
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    print(f"A @ v{i+1} = {A @ v}, lambda * v{i+1} = {lam * v}")  # should match

# PCA from scratch using eigendecomposition
from sklearn.datasets import load_iris
X = load_iris().data
X_centered = X - X.mean(axis=0)
cov_matrix = np.cov(X_centered.T)

eig_vals, eig_vecs = np.linalg.eigh(cov_matrix)  # eigh for symmetric matrices
# Sort by eigenvalue descending
idx = np.argsort(eig_vals)[::-1]
eig_vals = eig_vals[idx]
eig_vecs = eig_vecs[:, idx]

# Variance explained by each component
var_explained = eig_vals / eig_vals.sum()
print(f"Variance explained: {var_explained}")  # [0.924, 0.053, 0.017, 0.005]
# First 2 components capture ~97.7% of variance!

# Project to 2D
X_pca = X_centered @ eig_vecs[:, :2]

# SVD image compression
from PIL import Image
img = np.random.rand(100, 80)  # simulate grayscale image (use real image in practice)
U, S, Vt = np.linalg.svd(img, full_matrices=False)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for i, k in enumerate([1, 5, 20, 50]):
    # Keep only top k singular values
    img_compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    compression_ratio = (100 * 80) / (100 * k + k + k * 80)
    axes[i].imshow(img_compressed, cmap='gray')
    axes[i].set_title(f"Rank {k}\n{compression_ratio:.1f}x compression")
    axes[i].axis('off')
plt.suptitle("SVD Image Compression")
plt.tight_layout()
plt.savefig("svd_compression.png", dpi=100)
plt.show()

# Connection: PCA = SVD of centered data
U_data, S_data, Vt_data = np.linalg.svd(X_centered, full_matrices=False)
# Principal components from SVD match eigendecomposition
print(f"SVD-based PC1 direction: {Vt_data[0]}")
print(f"Eigen-based PC1 direction: {eig_vecs[:, 0]}")  # same (up to sign)
```

**Math Connections (ML3–ML4):**
- ML3: Eigenvalues as scaling factors; connecting PCA variance to eigenvalue magnitudes
- ML4: Characteristic equation det(A − λI) = 0; spectral decomposition for symmetric matrices; SVD as universal decomposition; Eckart-Young theorem for optimal low-rank approximation; connections to LSA, recommendation systems, and embeddings

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Eigenvectors — 3Blue1Brown | Video (17 min) | https://www.youtube.com/watch?v=PFDu9oVAE1g |
| SVD — Steve Brunton | Video series | https://www.youtube.com/watch?v=nbBvuuNVfco |
| SVD Image Compression — Computerphile | Video (12 min) | https://www.youtube.com/watch?v=DG7YTlGnCEo |
| Eigenvalues — Khan Academy | Interactive | https://www.khanacademy.org/math/linear-algebra/alternate-bases/eigen-everything/v/linear-algebra-introduction-to-eigenvalues-and-eigenvectors |
| SVD — MIT OCW | Lecture | https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-29-singular-value-decomposition |

**Week 18 Project:** Linear algebra applied:
1. Implement cosine similarity from scratch (numpy). Find nearest-neighbor words in pretrained embeddings (GloVe or Word2Vec).
2. Implement PCA from scratch using eigendecomposition. Apply it to a dataset and compare with scikit-learn's PCA.
3. Image compression with SVD: compress an image at different rank-k levels (k=1, 5, 10, 50, 100). Plot quality vs. compression ratio.
4. Write-up: explain how these three tasks are all connected through linear algebra.

---

