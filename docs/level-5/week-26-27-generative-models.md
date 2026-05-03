## Week 26–27: Generative Models

### Lesson 65: Generative Models — Variational Autoencoders (VAEs)


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 640 480" xmlns="http://www.w3.org/2000/svg" class="vae-svg" style="max-width:560px">
<defs>
<style>
.vae-title { font-family: Inter, sans-serif; font-size: 16px; font-weight: 600; fill: #1f2937; }
.vae-label { font-family: Inter, sans-serif; font-size: 13px; fill: #1f2937; font-weight: 500; }
.vae-text { font-family: Inter, sans-serif; font-size: 12px; fill: #64748b; }
.vae-value { font-family: JetBrains Mono, monospace; font-size: 11px; fill: #3b82f6; }
.vae-box { stroke-width: 2; fill-opacity: 0.1; }
.vae-encoder-box { stroke: #3b82f6; fill: #eff6ff; }
.vae-decoder-box { stroke: #10b981; fill: #f0fdf4; }
.vae-latent-box { stroke: #f59e0b; fill: #fef3c7; }
.vae-arrow { stroke: #1f2937; stroke-width: 2; fill: none; marker-end: url(#vae-arrowhead); }
.vae-dashed { stroke-dasharray: 5,5; }
@media (prefers-color-scheme: dark) {
  .vae-title { fill: #c9d1d9;         .vae-label { fill: #c9d1d9; }
      }
  .vae-label { fill: #c9d1d9; }
  .vae-text { fill: #8b949e; }
  .vae-value { fill: #58a6ff; }
  .vae-encoder-box { stroke: #58a6ff; fill: rgba(88, 166, 255, 0.1); }
  .vae-decoder-box { stroke: #3fb950; fill: rgba(63, 185, 80, 0.1); }
  .vae-latent-box { stroke: #d29922; fill: rgba(210, 153, 34, 0.1); }
  .vae-arrow { stroke: #c9d1d9; }
}
</style>
<marker id="vae-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#1f2937"/>
</marker>
<marker id="vae-red-arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#ef4444"/>
</marker>
<marker id="vae-amber-arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#f59e0b"/>
</marker>
</defs>

<!-- Title -->
<text x="320" y="30" text-anchor="middle" class="vae-title">Variational Autoencoder (VAE)</text>

<!-- Input x -->
<rect x="20" y="140" width="60" height="60" class="vae-box" stroke="#1f2937" fill="none" stroke-width="2"/>
<text x="50" y="175" text-anchor="middle" class="vae-label">x</text>

<!-- Arrow to encoder -->
<line x1="80" y1="170" x2="120" y2="170" class="vae-arrow"/>

<!-- Encoder box -->
<rect x="120" y="120" width="100" height="100" class="vae-box vae-encoder-box"/>
<text x="170" y="165" text-anchor="middle" class="vae-label">Encoder</text>

<!-- Arrow to outputs -->
<line x1="220" y1="145" x2="260" y2="130" class="vae-arrow"/>
<line x1="220" y1="195" x2="260" y2="210" class="vae-arrow"/>

<!-- Mean (mu) output -->
<rect x="260" y="100" width="60" height="40" class="vae-box" stroke="#3b82f6" fill="none" stroke-width="2"/>
<text x="290" y="128" text-anchor="middle" class="vae-value">&#956;</text>

<!-- Sigma output -->
<rect x="260" y="200" width="60" height="40" class="vae-box" stroke="#3b82f6" fill="none" stroke-width="2"/>
<text x="290" y="228" text-anchor="middle" class="vae-value">&#963;</text>

<!-- Epsilon random variable -->
<rect x="260" y="310" width="60" height="40" class="vae-box" stroke="#8b5cf6" fill="none" stroke-width="2"/>
<text x="290" y="338" text-anchor="middle" class="vae-value">&#949;~N(0,1)</text>

<!-- Reparameterization arrows -->
<path d="M 320 120 L 360 160" class="vae-arrow vae-dashed"/>
<path d="M 320 220 L 360 160" class="vae-arrow vae-dashed"/>
<path d="M 320 330 L 360 160" class="vae-arrow vae-dashed"/>

<!-- Reparameterization formula -->
<text x="370" y="155" class="vae-text" font-size="11">z = &#956; + &#963;&#8857;&#949;</text>

<!-- Latent space z -->
<rect x="360" y="130" width="70" height="60" class="vae-box vae-latent-box"/>
<text x="395" y="165" text-anchor="middle" class="vae-label">z</text>
<text x="395" y="180" text-anchor="middle" class="vae-text" font-size="10">(latent)</text>

<!-- Arrow to decoder -->
<line x1="430" y1="160" x2="470" y2="160" class="vae-arrow"/>

<!-- Decoder box -->
<rect x="470" y="110" width="100" height="100" class="vae-box vae-decoder-box"/>
<text x="520" y="158" text-anchor="middle" class="vae-label">Decoder</text>

<!-- Arrow to output -->
<line x1="570" y1="160" x2="600" y2="160" class="vae-arrow"/>

<!-- Output x-hat -->
<rect x="600" y="130" width="30" height="60" class="vae-box" stroke="#10b981" fill="none" stroke-width="2"/>
<text x="615" y="165" text-anchor="middle" class="vae-label">x&#x302;</text>

<!-- Loss terms below -->
<rect x="120" y="320" width="150" height="60" class="vae-box" stroke="#ef4444" fill="none" stroke-width="2"/>
<text x="195" y="340" text-anchor="middle" class="vae-label" font-size="12">Reconstruction Loss</text>
<text x="195" y="360" text-anchor="middle" class="vae-value" font-size="10">||x - x&#x302;||&#xB2;</text>

<rect x="370" y="320" width="150" height="60" class="vae-box" stroke="#f59e0b" fill="none" stroke-width="2"/>
<text x="445" y="340" text-anchor="middle" class="vae-label" font-size="12">KL Divergence</text>
<text x="445" y="360" text-anchor="middle" class="vae-value" font-size="10">KL(q||p)</text>

<!-- Loss arrows: from encoder/decoder bottom area down to loss boxes -->
<!-- Reconstruction Loss arrow: from decoder bottom-left area (195, 210) down to loss box top (195, 320) -->
<path d="M 195 220 L 195 320" stroke="#ef4444" stroke-width="2" fill="none" marker-end="url(#vae-red-arrow)" stroke-dasharray="4,4"/>
<!-- KL Divergence arrow: from latent bottom (395, 190) down to KL box top (445, 320) -->
<path d="M 395 190 Q 395 260 445 320" stroke="#f59e0b" stroke-width="2" fill="none" marker-end="url(#vae-amber-arrow)" stroke-dasharray="4,4"/>

</svg>
<div class="diagram-caption">Figure: Figure: VAE architecture with encoder, reparameterization trick, and decoder with dual losses</div>
</div>

A **Variational Autoencoder (VAE)** consists of two networks:

- **Encoder**: compresses input x into a *distribution* in latent space (not a single point)
- **Decoder**: reconstructs x from a sample drawn from that distribution

**Why a Distribution, Not a Point?**

A regular autoencoder maps each input to a single point in latent space. The space between those points is undefined — if you sample randomly, you get garbage. A VAE maps each input to a *Gaussian distribution* (mean μ and variance σ²). This fills the latent space smoothly, making it possible to sample *anywhere* and get a realistic output.

**The Reparameterization Trick**

Sampling is not differentiable — you can't backpropagate through a random number. The trick: instead of z ~ N(μ, σ²), compute z = μ + σ × ε where ε ~ N(0, 1). Now the randomness is in ε (which doesn't depend on parameters), and μ and σ are deterministic functions that gradients can flow through.

**The ELBO — The VAE Training Objective**

The VAE maximizes the **Evidence Lower Bound (ELBO)**:

Two terms:

1. **Reconstruction loss**: how well the decoder reconstructs the input (e.g., MSE or cross-entropy)
2. **KL divergence**: how close the encoder's distribution Q(z|x) is to the prior P(z) = N(0, I). This regularizes the latent space, preventing the encoder from "cheating" by using arbitrarily narrow distributions.

python

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, input_dim=784, latent_dim=20):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU())
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, input_dim), nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)      # ε ~ N(0, I)
        return mu + std * eps             # z = μ + σε

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss (binary cross-entropy)
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # KL divergence: KL(N(μ,σ²) || N(0,1))
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss

# Usage
vae = VAE()
x = torch.randn(32, 784).sigmoid()  # batch of 32 images
recon, mu, logvar = vae(x)
loss = vae_loss(recon, x, mu, logvar)
print(f"VAE loss: {loss.item():.1f}")
print(f"Latent space: {mu.shape}")  # (32, 20) — 20-dim latent space

# Generate new images by sampling latent space
z_sample = torch.randn(10, 20)  # sample 10 points from N(0,I)
generated = vae.decode(z_sample)
print(f"Generated {generated.shape[0]} new images")
```

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Autoencoders — StatQuest | Video (15 min) | <https://www.youtube.com/watch?v=7mRfwaGGAPg> |
| VAE Tutorial — Jaan Altosaar | Blog | <https://jaan.io/what-is-variational-autoencoder-vae-tutorial/> |
| Understanding VAEs — Lil'Log | Blog | <https://lilianweng.github.io/posts/2018-08-12-vae/> |
| Variational Autoencoders — Arxiv Insights | Video (16 min) | <https://www.youtube.com/watch?v=9zKuYvjFFS8> |
| PyTorch VAE Example | Code | <https://github.com/pytorch/examples/tree/main/vae> |

---

### Lesson 66: Generative Models — GANs


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 680 480" xmlns="http://www.w3.org/2000/svg" class="gan-svg" style="max-width:560px">
<defs>
<style>
.gan-title { font-family: Inter, sans-serif; font-size: 16px; font-weight: 600; fill: #1f2937; }
.gan-label { font-family: Inter, sans-serif; font-size: 13px; fill: #1f2937; font-weight: 500; }
.gan-text { font-family: Inter, sans-serif; font-size: 12px; fill: #64748b; }
.gan-value { font-family: JetBrains Mono, monospace; font-size: 11px; fill: #1f2937; }
.gan-box { stroke-width: 2.5; fill-opacity: 0.15; }
.gan-generator { stroke: #10b981; fill: #f0fdf4; }
.gan-discriminator { stroke: #ef4444; fill: rgba(239, 68, 68, 0.1); }
.gan-arrow { stroke: #1f2937; stroke-width: 2.5; fill: none; marker-end: url(#gan-arrowhead); }
.gan-feedback { stroke: #8b5cf6; stroke-width: 2; stroke-dasharray: 4,4; marker-end: url(#gan-feedback-arrow); }
.gan-data-arrow { stroke: #3b82f6; stroke-width: 2; }
@media (prefers-color-scheme: dark) {
  .gan-title { fill: #c9d1d9;         .gan-label { fill: #c9d1d9; }
        .gan-value { fill: #c9d1d9; }
      }
  .gan-label { fill: #c9d1d9; }
  .gan-text { fill: #8b949e; }
  .gan-value { fill: #c9d1d9; }
  .gan-generator { stroke: #3fb950; fill: rgba(63, 185, 80, 0.1); }
  .gan-discriminator { stroke: #f85149; fill: rgba(248, 81, 73, 0.1); }
  .gan-arrow { stroke: #c9d1d9; }
  .gan-feedback { stroke: #d29922; }
  .gan-data-arrow { stroke: #58a6ff; }
        .gan-value { fill: #c9d1d9; }
      }
</style>
<marker id="gan-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#1f2937"/>
</marker>
<marker id="gan-feedback-arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#8b5cf6"/>
</marker>
</defs>

<!-- Title -->
<text x="340" y="30" text-anchor="middle" class="gan-title">Generative Adversarial Network (GAN)</text>

<!-- Real Data input (top left) -->
<rect x="30" y="60" width="80" height="50" class="gan-box" stroke="#3b82f6" fill="none" stroke-width="2"/>
<text x="70" y="90" text-anchor="middle" class="gan-label">Real Data</text>

<!-- Arrow from real data to discriminator -->
<line x1="110" y1="85" x2="200" y2="100" class="gan-data-arrow" marker-end="url(#gan-arrowhead)"/>

<!-- Generator box (left side) -->
<rect x="30" y="220" width="120" height="100" class="gan-box gan-generator"/>
<text x="90" y="260" text-anchor="middle" class="gan-label" font-weight="600">Generator G</text>

<!-- Noise input -->
<rect x="30" y="340" width="80" height="40" class="gan-box" stroke="#64748b" fill="none" stroke-width="2"/>
<text x="70" y="365" text-anchor="middle" class="gan-value">z ~ N(0,1)</text>

<!-- Arrow from noise to generator -->
<line x1="70" y1="340" x2="90" y2="320" class="gan-arrow"/>

<!-- Arrow from generator to discriminator (fake image) -->
<path d="M 150 260 L 200 180" class="gan-arrow"/>
<text x="160" y="210" class="gan-text" font-size="11">Fake Image</text>

<!-- Discriminator box (right side) -->
<rect x="200" y="60" width="130" height="200" class="gan-box gan-discriminator"/>
<text x="265" y="145" text-anchor="middle" class="gan-label" font-weight="600">Discriminator D</text>

<!-- Discriminator output -->
<rect x="380" y="130" width="100" height="60" class="gan-box" stroke="#ef4444" fill="none" stroke-width="2"/>
<text x="430" y="160" text-anchor="middle" class="gan-label">Real / Fake</text>

<!-- Arrow from discriminator to output -->
<line x1="330" y1="160" x2="380" y2="160" class="gan-arrow"/>

<!-- Feedback arrow from D to G -->
<path d="M 200 240 Q 100 400 90 320" class="gan-feedback"/>
<!-- "gradient signal" text moved to x=130, y=420 to avoid overlapping noise box (30-110, 340-380) -->
<text x="130" y="420" class="gan-text" font-size="11">gradient signal</text>

<!-- Loss description -->
<rect x="150" y="380" width="380" height="80" class="gan-box" stroke="#1f2937" fill="none" stroke-width="1.5"/>
<text x="340" y="405" text-anchor="middle" class="gan-label" font-size="13">Adversarial Game:</text>
<text x="340" y="430" text-anchor="middle" class="gan-text" font-size="12">G tries to fool D by generating realistic fake images</text>
<text x="340" y="450" text-anchor="middle" class="gan-text" font-size="12">D tries to distinguish real from fake</text>

</svg>
<div class="diagram-caption">Figure: Figure: GAN architecture with generator and discriminator in adversarial competition</div>
</div>

**Generative Adversarial Networks (GANs)** frame generation as a game between two networks: a **Generator** (G) that creates fake data, and a **Discriminator** (D) that tries to tell real from fake. They train adversarially — G tries to fool D, and D tries to catch G. At equilibrium, G produces data indistinguishable from real.

**The Minimax Game:**

min\_G max\_D V(D, G) = E[log D(x)] + E[log(1 − D(G(z)))]

D wants to maximize: assign high probability to real data (D(x) → 1) and low probability to fake data (D(G(z)) → 0). G wants to minimize: make D assign high probability to fake data (D(G(z)) → 1).

**Worked Example — The Counterfeiter and the Detective:**

Imagine a counterfeiter (Generator) trying to print fake money and a detective (Discriminator) trying to spot fakes:

- Round 1: Counterfeiter prints terrible fakes. Detective catches them easily (D accuracy = 99%).
- Round 5: Counterfeiter improves. Detective still catches most (D accuracy = 80%).
- Round 50: Fakes are nearly perfect. Detective is basically guessing (D accuracy ≈ 50%).

When D accuracy = 50%, the generator has won — the fakes are indistinguishable from real.

**Mode Collapse — The GAN's Achilles Heel**

Sometimes the generator finds *one* output that fools the discriminator and produces only that. Asked to generate faces, it generates the same face every time. This is **mode collapse** — the generator captures only one mode of the data distribution.

**Wasserstein GAN (WGAN):** Replaces the standard GAN loss with the Wasserstein distance (Earth Mover's Distance), which provides smooth gradients even when the distributions are far apart. This dramatically stabilizes training and reduces mode collapse.

python

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim=100, output_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, output_dim), nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# Training loop (simplified)
latent_dim = 100
G = Generator(latent_dim)
D = Discriminator()
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
criterion = nn.BCELoss()

# One training step
real_data = torch.randn(64, 784).sigmoid()  # batch of real data
z = torch.randn(64, latent_dim)              # random noise

# Train Discriminator: maximize log(D(real)) + log(1-D(fake))
fake_data = G(z).detach()
d_real = D(real_data)
d_fake = D(fake_data)
loss_D = criterion(d_real, torch.ones_like(d_real)) + criterion(d_fake, torch.zeros_like(d_fake))
opt_D.zero_grad(); loss_D.backward(); opt_D.step()

# Train Generator: minimize log(1-D(G(z))) ≡ maximize log(D(G(z)))
fake_data = G(z)
d_fake = D(fake_data)
loss_G = criterion(d_fake, torch.ones_like(d_fake))  # want D to think fake is real
opt_G.zero_grad(); loss_G.backward(); opt_G.step()

print(f"D loss: {loss_D.item():.4f}, G loss: {loss_G.item():.4f}")
print(f"D(real): {d_real.mean().item():.3f}, D(fake): {d_fake.mean().item():.3f}")
```

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| GANs — Computerphile | Video (15 min) | <https://www.youtube.com/watch?v=Sw9r8CL98N0> |
| GAN Lab — Interactive | Interactive visualization | <https://poloclub.github.io/ganlab/> |
| The GAN Zoo | Paper collection | <https://github.com/hindupuravinash/the-gan-zoo> |
| WGAN — Explained | Video (20 min) | <https://www.youtube.com/watch?v=pG0QZ7OddX4> |
| Generative Models — Lil'Log | Blog | <https://lilianweng.github.io/posts/2017-08-20-gan/> |

---

### Lesson 67: Generative Models — Diffusion Models

Diffusion models are behind Stable Diffusion, DALL-E, Midjourney, and modern image/video generation. They work by a beautifully simple idea: learn to **reverse noise**. Start with real data, gradually add Gaussian noise until it becomes pure static, then train a neural network to reverse each step.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 500 420" xmlns="http://www.w3.org/2000/svg" class="diffusion-svg" style="max-width:560px">
<defs>
<style>
.diffusion-title { font-family: Inter, sans-serif; font-size: 16px; font-weight: 600; fill: #1f2937; }
.diffusion-label { font-family: Inter, sans-serif; font-size: 13px; fill: #1f2937; font-weight: 500; }
.diffusion-text { font-family: Inter, sans-serif; font-size: 12px; fill: #64748b; }
.diffusion-process-label { font-family: Inter, sans-serif; font-size: 11px; fill: #1f2937; font-style: italic; }
.diffusion-arrow { stroke: #1f2937; stroke-width: 2.5; fill: none; marker-end: url(#diff-arrowhead); }
.diffusion-shape { stroke: #1f2937; stroke-width: 1.5; }
.noise-overlay { opacity: 0.3; fill: #64748b; }
@media (prefers-color-scheme: dark) {
  .diffusion-title { fill: #c9d1d9;         .diffusion-label { fill: #c9d1d9; }
        .diffusion-process-label { fill: #c9d1d9; }
      }
  .diffusion-label { fill: #c9d1d9; }
  .diffusion-text { fill: #8b949e; }
  .diffusion-process-label { fill: #8b949e; }
  .diffusion-arrow { stroke: #c9d1d9; }
  .diffusion-shape { stroke: #c9d1d9; }
        .diffusion-process-label { fill: #c9d1d9; }
      }
</style>
<marker id="diff-arrowhead" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
  <polygon points="0 0, 10 3, 0 6" fill="#1f2937"/>
</marker>
</defs>

<!-- Title -->
<text x="250" y="30" text-anchor="middle" class="diffusion-title">Diffusion Model: Forward &amp; Reverse Process</text>

<!-- FORWARD PROCESS (Top Row) -->
<text x="50" y="80" class="diffusion-process-label">Forward: add noise (q)</text>

<!-- Stage 1: Clean image -->
<circle cx="80" cy="140" r="35" class="diffusion-shape" fill="#3b82f6" opacity="0.8"/>
<text x="80" y="150" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=0</text>

<!-- Arrow 1 -->
<line x1="115" y1="140" x2="155" y2="140" class="diffusion-arrow"/>

<!-- Stage 2: Slightly noisy -->
<circle cx="190" cy="140" r="35" class="diffusion-shape" fill="#3b82f6" opacity="0.7"/>
<g>
  <circle cx="175" cy="125" r="3" class="noise-overlay"/>
  <circle cx="200" cy="130" r="2.5" class="noise-overlay"/>
  <circle cx="185" cy="150" r="2" class="noise-overlay"/>
  <circle cx="210" cy="145" r="2.5" class="noise-overlay"/>
</g>
<text x="190" y="150" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=1</text>

<!-- Arrow 2 -->
<line x1="225" y1="140" x2="265" y2="140" class="diffusion-arrow"/>

<!-- Stage 3: More noisy -->
<circle cx="300" cy="140" r="35" class="diffusion-shape" fill="#7c7c7c" opacity="0.6"/>
<g>
  <circle cx="280" cy="120" r="4" class="noise-overlay"/>
  <circle cx="310" cy="125" r="3.5" class="noise-overlay"/>
  <circle cx="275" cy="155" r="3" class="noise-overlay"/>
  <circle cx="315" cy="150" r="3.5" class="noise-overlay"/>
  <circle cx="295" cy="165" r="2.5" class="noise-overlay"/>
  <circle cx="305" cy="135" r="3" class="noise-overlay"/>
</g>
<text x="300" y="150" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=2</text>

<!-- Arrow 3 -->
<line x1="335" y1="140" x2="375" y2="140" class="diffusion-arrow"/>

<!-- Stage 4: Pure noise -->
<circle cx="410" cy="140" r="35" class="diffusion-shape" fill="#9ca3af" opacity="0.5"/>
<g>
  <circle cx="385" cy="115" r="4.5" class="noise-overlay"/>
  <circle cx="420" cy="120" r="4" class="noise-overlay"/>
  <circle cx="390" cy="160" r="4" class="noise-overlay"/>
  <circle cx="425" cy="155" r="4.5" class="noise-overlay"/>
  <circle cx="405" cy="140" r="3.5" class="noise-overlay"/>
  <circle cx="415" cy="145" r="3" class="noise-overlay"/>
  <circle cx="395" cy="135" r="3" class="noise-overlay"/>
</g>
<text x="410" y="150" text-anchor="middle" class="diffusion-label" fill="white" font-size="9">t=T</text>

<!-- REVERSE PROCESS (Bottom Row) -->
<text x="50" y="260" class="diffusion-process-label">Reverse: denoise (p_&#x3B8;)</text>

<!-- Stage 4 (bottom): Pure noise -->
<circle cx="410" cy="320" r="35" class="diffusion-shape" fill="#9ca3af" opacity="0.5"/>
<g>
  <circle cx="385" cy="295" r="4.5" class="noise-overlay"/>
  <circle cx="420" cy="300" r="4" class="noise-overlay"/>
  <circle cx="390" cy="340" r="4" class="noise-overlay"/>
  <circle cx="425" cy="335" r="4.5" class="noise-overlay"/>
  <circle cx="405" cy="320" r="3.5" class="noise-overlay"/>
  <circle cx="415" cy="325" r="3" class="noise-overlay"/>
  <circle cx="395" cy="315" r="3" class="noise-overlay"/>
</g>
<text x="410" y="330" text-anchor="middle" class="diffusion-label" fill="white" font-size="9">t=T</text>

<!-- Arrow (left) -->
<line x1="375" y1="320" x2="335" y2="320" class="diffusion-arrow"/>

<!-- Stage 3 (bottom): More noisy -->
<circle cx="300" cy="320" r="35" class="diffusion-shape" fill="#7c7c7c" opacity="0.6"/>
<g>
  <circle cx="280" cy="300" r="4" class="noise-overlay"/>
  <circle cx="310" cy="305" r="3.5" class="noise-overlay"/>
  <circle cx="275" cy="335" r="3" class="noise-overlay"/>
  <circle cx="315" cy="330" r="3.5" class="noise-overlay"/>
  <circle cx="295" cy="345" r="2.5" class="noise-overlay"/>
</g>
<text x="300" y="330" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=2</text>

<!-- Arrow (left) -->
<line x1="265" y1="320" x2="225" y2="320" class="diffusion-arrow"/>

<!-- Stage 2 (bottom): Slightly noisy -->
<circle cx="190" cy="320" r="35" class="diffusion-shape" fill="#3b82f6" opacity="0.7"/>
<g>
  <circle cx="175" cy="305" r="3" class="noise-overlay"/>
  <circle cx="200" cy="310" r="2.5" class="noise-overlay"/>
  <circle cx="185" cy="330" r="2" class="noise-overlay"/>
  <circle cx="210" cy="325" r="2.5" class="noise-overlay"/>
</g>
<text x="190" y="330" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=1</text>

<!-- Arrow (left) -->
<line x1="155" y1="320" x2="115" y2="320" class="diffusion-arrow"/>

<!-- Stage 1 (bottom): Clean image -->
<circle cx="80" cy="320" r="35" class="diffusion-shape" fill="#3b82f6" opacity="0.8"/>
<text x="80" y="330" text-anchor="middle" class="diffusion-label" fill="white" font-size="10">t=0</text>

<!-- Bottom description -->
<rect x="40" y="370" width="420" height="35" fill="none" stroke="#e5e7eb" stroke-width="1.5" rx="4"/>
<text x="250" y="393" text-anchor="middle" class="diffusion-text" font-size="11">Neural network learns to reverse noise addition step by step</text>

</svg>
<div class="diagram-caption">Figure: Figure: Diffusion process showing forward noise addition and reverse denoising</div>
</div>

**The Forward Process — Adding Noise:**

Start with a clean image x₀. At each step t, add a small amount of Gaussian noise:

xₜ = √(αₜ) × xₜ₋₁ + √(1 − αₜ) × ε, where ε ~ N(0, I)

After T steps (typically T = 1000), the image is pure noise. The key insight: because Gaussian noise is additive, you can skip directly to any step t:

xₜ = √(ᾱₜ) × x₀ + √(1 − ᾱₜ) × ε

where ᾱₜ = Π αᵢ (cumulative product of noise schedule).

**The Reverse Process — Denoising:**

A neural network (typically a U-Net) learns to predict the noise ε that was added at each step. Given noisy image xₜ and timestep t, it predicts ε̂ = fθ(xₜ, t). The training loss is simply:

L = ‖ε − fθ(xₜ, t)‖²

Mean squared error between the actual noise and the predicted noise. To generate a new image: start from pure noise xₜ and iteratively denoise: xₜ₋₁ = (1/√αₜ)(xₜ − (1−αₜ)/√(1−ᾱₜ) × ε̂) + σₜz.

**Why Diffusion Models Won:**

- **Training stability**: simple MSE loss, no adversarial dynamics (unlike GANs)
- **Mode coverage**: they don't suffer from mode collapse
- **Controllability**: classifier-free guidance allows precise text-to-image control
- **Quality**: state-of-the-art image quality

python

```python
import torch
import torch.nn as nn
import numpy as np

# Simplified diffusion model concepts
class SimpleDiffusion:
    def __init__(self, T=1000):
        self.T = T
        # Linear noise schedule
        self.betas = np.linspace(1e-4, 0.02, T)
        self.alphas = 1 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)  # cumulative product

    def add_noise(self, x0, t):
        """Forward process: add noise to x0 at timestep t."""
        alpha_bar = self.alpha_bars[t]
        noise = torch.randn_like(x0)
        xt = np.sqrt(alpha_bar) * x0 + np.sqrt(1 - alpha_bar) * noise
        return xt, noise

    def visualize_forward(self, x0):
        """Show progressive noising."""
        print("Forward diffusion (noise levels):")
        for t in [0, 100, 250, 500, 750, 999]:
            alpha_bar = self.alpha_bars[t]
            signal_ratio = np.sqrt(alpha_bar)
            noise_ratio = np.sqrt(1 - alpha_bar)
            snr_db = 10 * np.log10(alpha_bar / (1 - alpha_bar + 1e-8))
            print(f"  t={t:4d}: signal={signal_ratio:.3f}, "
                  f"noise={noise_ratio:.3f}, SNR={snr_db:+.1f}dB")

diffusion = SimpleDiffusion(T=1000)
x0 = torch.randn(1, 3, 32, 32)  # a "clean image"
diffusion.visualize_forward(x0)

# The denoising network would be a U-Net in practice
# Here's a simplified version
class SimpleDenoiser(nn.Module):
    def __init__(self, channels=3, dim=64):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.net = nn.Sequential(
            nn.Conv2d(channels, dim, 3, padding=1), nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1), nn.SiLU(),
            nn.Conv2d(dim, channels, 3, padding=1)
        )

    def forward(self, x, t):
        # In practice, t is embedded and injected into every layer
        return self.net(x)  # predicts the noise

# Training step (simplified)
model = SimpleDenoiser()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Sample a random timestep and add noise
t = np.random.randint(0, 1000)
x_noisy, true_noise = diffusion.add_noise(x0, t)

# Predict noise and compute loss
predicted_noise = model(x_noisy, torch.tensor([t / 1000.0]))
loss = nn.functional.mse_loss(predicted_noise, true_noise)
print(f"\nDenoising loss at t={t}: {loss.item():.4f}")
```

**Free Resources:**

| Resource | Type | Link |
| --- | --- | --- |
| Diffusion Models — Lil'Log | Blog (comprehensive) | <https://lilianweng.github.io/posts/2021-07-11-diffusion-models/> |
| What are Diffusion Models? — Computerphile | Video (18 min) | <https://www.youtube.com/watch?v=344w5h24-h8> |
| The Illustrated Stable Diffusion — Jay Alammar | Blog | <https://jalammar.github.io/illustrated-stable-diffusion/> |
| Denoising Diffusion — Hugging Face | Course | <https://huggingface.co/learn/diffusion-course> |
| DDPM Paper | Paper | <https://arxiv.org/abs/2006.11239> |

---
