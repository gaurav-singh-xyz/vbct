# Verify-Before-Commit Transformer

**VBCT** is an experimental decoder-only Transformer that treats each block’s residual update as a proposal, then learns whether to **accept it, correct it, or skip it** before committing it to the residual stream.

The current repository contains a dense, soft-routing implementation, a standard Transformer baseline, mathematical tests, training code, evaluation tools, and preliminary Tiny Shakespeare results.

> **Status:** Early research prototype. The current results demonstrate implementation and training feasibility. They do not yet establish that VBCT is superior to a parameter-matched Transformer or that its critic performs semantic verification.

---

## The Research Question

A standard Transformer block computes an update and writes it directly to the residual stream:

$$
H^{(\ell+1)} = H^{(\ell)} + \Delta^{(\ell)}.
$$

For the pre-RMSNorm, attention-plus-SwiGLU block used here:

$$
\Delta^{(\ell)} = A^{(\ell)} + F^{(\ell)}.
$$

VBCT asks:

> **Must every completed Transformer update be committed unconditionally?**

Instead of immediately committing $\Delta^{(\ell)}$, VBCT treats it as a proposal:

$$
P^{(\ell)} = A^{(\ell)} + F^{(\ell)}.
$$

The model then constructs critic evidence, generates an alternative correction, and predicts token-wise accept, correct, and skip probabilities before updating the residual stream.

The central hypothesis is:

$$
\boxed{
\text{Learned conditional residual commitment may improve language modelling or robustness.}
}
$$

This hypothesis remains under evaluation.

---

## Architecture

VBCT retains the outer structure of a GPT-style decoder-only language model:

```text
Token IDs
   │
   ▼
Token Embeddings
   │
   ▼
VBCT Block 0 → VBCT Block 1 → ... → VBCT Block (L - 1)
   │
   ▼
Final RMSNorm
   │
   ▼
Vocabulary Projection
   │
   ▼
Next-Token Probabilities
```

The architectural change occurs inside each block.

### Standard Transformer Block

```text
Current State H^(ℓ)
   │
   ▼
Causal Self-Attention ──▶ Attention Update A^(ℓ)
   │
   ▼
Temporary State U^(ℓ) = H^(ℓ) + A^(ℓ)
   │
   ▼
SwiGLU FFN ─────────────▶ FFN Update F^(ℓ)
   │
   ▼
Commit: H^(ℓ+1) = H^(ℓ) + A^(ℓ) + F^(ℓ)
```

The combined update is:

$$
P^{(\ell)} = A^{(\ell)} + F^{(\ell)}.
$$

A standard Transformer commits it directly:

$$
H^{(\ell+1)} = H^{(\ell)} + P^{(\ell)}.
$$

### VBCT Block

```text
                Current State H^(ℓ)
                        │
                        ▼
           ┌─────────────────────────┐
           │     Proposal Branch     │
           │  Causal MHA + SwiGLU FFN│
           └────────────┬────────────┘
                        │
                        ▼
                  Proposal P^(ℓ)
                        │
                        ▼
           ┌─────────────────────────┐
           │      Critic Branch      │
           └────────────┬────────────┘
                        │
                        ▼
              Critic Evidence C^(ℓ)
                        │
             ┌──────────┴──────────┐
             ▼                     ▼
  ┌─────────────────────┐ ┌─────────────────────┐
  │  Commit Controller  │ │   Corrector Branch  │
  └──────────┬──────────┘ └──────────┬──────────┘
             │                       │
             ▼                       ▼
     G_A^(ℓ), G_C^(ℓ), G_S^(ℓ)     R^(ℓ)
             │                       │
             └───────────┬───────────┘
                         ▼
             ┌───────────────────────┐
             │ Conditional Commit (γ_ℓ)│
             └───────────┬───────────┘
                         │
                         ▼
                Next State H^(ℓ+1)
```

The canonical commitment equation is:

$$
\boxed{
H^{(\ell+1)} = H^{(\ell)} + \gamma_\ell \left[ G_A^{(\ell)} \odot P^{(\ell)} + G_C^{(\ell)} \odot R^{(\ell)} \right].
}
$$

Here:

- $P^{(\ell)}$ is the original attention-plus-FFN proposal;
- $C^{(\ell)}$ is learned critic evidence;
- $R^{(\ell)}$ is an alternative corrective update;
- $G_A^{(\ell)}$ is the accept probability;
- $G_C^{(\ell)}$ is the correct probability;
- $G_S^{(\ell)}$ is the skip probability;
- $\gamma_\ell > 0$ is a learned block-level residual scale.

For every token:

$$
G_A^{(\ell)} + G_C^{(\ell)} + G_S^{(\ell)} = 1.
$$

The skip route contributes zero directly:

$$
G_S^{(\ell)} \odot 0 = 0.
$$

It still affects the update by reducing the probability mass available to the accept and correct routes.

---

## How VBCT Works

### 1. Proposal Branch

The Proposal Branch uses standard causal self-attention followed by a SwiGLU FFN.

Attention produces:

$$
A^{(\ell)} = \operatorname{CausalMHA}^{(\ell)}\!\left(\operatorname{RMSNorm}_A^{(\ell)}\!\left(H^{(\ell)}\right)\right).
$$

A temporary state is formed:

$$
U^{(\ell)} = H^{(\ell)} + A^{(\ell)}.
$$

The FFN produces:

$$
F^{(\ell)} = \operatorname{SwiGLU}^{(\ell)}\!\left(\operatorname{RMSNorm}_F^{(\ell)}\!\left(U^{(\ell)}\right)\right).
$$

The complete proposal is:

$$
\boxed{
P^{(\ell)} = A^{(\ell)} + F^{(\ell)}.
}
$$

This is the same combined update used by the standard baseline. VBCT changes what happens before it reaches the residual stream.

### 2. Critic Branch

The critic receives the current state and proposal. After separate RMS normalisation, it constructs:

$$
Z_C^{(\ell)} = \left[\, \bar{H}_C^{(\ell)} \,;\; \bar{P}_C^{(\ell)} \,;\; \bar{H}_C^{(\ell)} \odot \bar{P}_C^{(\ell)} \,;\; \left\vert{}\bar{H}_C^{(\ell)} - \bar{P}_C^{(\ell)}\right\vert{} \,\right].
$$

These features represent:

- the current hidden state ($\bar{H}_C^{(\ell)}$);
- the proposed update ($\bar{P}_C^{(\ell)}$);
- feature-wise state-proposal interaction ($\bar{H}_C^{(\ell)} \odot \bar{P}_C^{(\ell)}$);
- feature-wise state-proposal disagreement ($\vert{}\bar{H}_C^{(\ell)} - \bar{P}_C^{(\ell)}\vert{}$).

A bottleneck MLP produces:

$$
C^{(\ell)} = \operatorname{Critic}^{(\ell)}\!\left(H^{(\ell)}, P^{(\ell)}\right).
$$

The critic creates learned evidence. It is not assumed to detect factual truth or reasoning correctness.

### 3. Corrector Branch

The Corrector receives:

$$
H^{(\ell)}, \quad P^{(\ell)}, \quad C^{(\ell)}.
$$

Its input is:

$$
Z_R^{(\ell)} = \left[\, \bar{H}_R^{(\ell)} \,;\; \bar{P}_R^{(\ell)} \,;\; \bar{C}_R^{(\ell)} \,\right].
$$

A bottleneck SwiGLU network generates:

$$
R^{(\ell)} = \operatorname{Corrector}^{(\ell)}\!\left(H^{(\ell)}, P^{(\ell)}, C^{(\ell)}\right).
$$

The correction is an alternative update. It is not required to equal $-P^{(\ell)}$.

### 4. Commit Controller

The controller receives:

- normalised state ($\bar{H}_G^{(\ell)}$);
- normalised proposal ($\bar{P}_G^{(\ell)}$);
- normalised critic evidence ($\bar{C}_G^{(\ell)}$);
- proposal RMS magnitude ($M_P^{(\ell)}$);
- state-proposal cosine similarity ($S_{HP}^{(\ell)}$).

Its input is:

$$
Z_G^{(\ell)} = \left[\, \bar{H}_G^{(\ell)} \,;\; \bar{P}_G^{(\ell)} \,;\; \bar{C}_G^{(\ell)} \,;\; M_P^{(\ell)} \,;\; S_{HP}^{(\ell)} \,\right].
$$

The controller produces three logits:

$$
\Lambda^{(\ell)} \in \mathbb{R}^{B \times T \times 3}.
$$

Route probabilities are:

$$
\left[G_A^{(\ell)},\; G_C^{(\ell)},\; G_S^{(\ell)}\right] = \operatorname{softmax}\!\left(\frac{\Lambda^{(\ell)}}{\tau}\right).
$$

The current implementation uses soft routing, so these values mix the branches rather than necessarily selecting one discrete route.

### 5. Conditional Commitment

The selected update is:

$$
\Delta_{\mathrm{VBCT}}^{(\ell)} = G_A^{(\ell)} \odot P^{(\ell)} + G_C^{(\ell)} \odot R^{(\ell)}.
$$

Each block has a learned positive scale:

$$
\gamma_\ell = \operatorname{softplus}(\rho_\ell).
$$

The residual commitment is:

$$
H^{(\ell+1)} = H^{(\ell)} + \gamma_\ell \Delta_{\mathrm{VBCT}}^{(\ell)}.
$$

---

## Standard Transformer Recovery

VBCT reduces to the standard Transformer block when:

$$
G_A^{(\ell)} = 1, \qquad G_C^{(\ell)} = 0, \qquad G_S^{(\ell)} = 0, \qquad \gamma_\ell = 1.
$$

Then:

$$
H^{(\ell+1)} = H^{(\ell)} + P^{(\ell)}.
$$

Because $P^{(\ell)} = A^{(\ell)} + F^{(\ell)}$, the result is:

$$
H^{(\ell+1)} = H^{(\ell)} + A^{(\ell)} + F^{(\ell)}.
$$

The implementation includes forced-accept, forced-correct, and forced-skip tests.

---

## Why Build VBCT?

VBCT is designed to investigate four possibilities.

### 1. Robustness to Harmful Internal Updates

If a proposal is damaged or unhelpful, the controller may learn to reduce acceptance and use correction or skipping instead. *This is a hypothesis; controlled proposal-corruption experiments are required to test it.*

### 2. Token-Wise Conditional Processing

Different tokens may benefit from different update strategies within the same layer. VBCT produces token-wise gates:

$$
G_A, G_C, G_S \in \mathbb{R}^{B \times T \times 1}.
$$

### 3. Explicit Residual-Routing Diagnostics

VBCT exposes route probabilities, correction behaviour, and proposal-correction similarity for analysis. These diagnostics describe learned internal behaviour, but their route names must not automatically be interpreted as semantic reasoning decisions.

### 4. Future Conditional Computation

A later hard-routing implementation could execute the corrector only for tokens assigned to the correction route. *The present implementation is dense and does not provide compute savings.*

---

## Project Structure

The implementation uses separate modules so each architectural component can be tested independently.

```text
vbct_project/
├── config.py        # Model dimensions, route priors, temperatures, optimisation & training settings
├── layers.py        # Shared blocks: RMSNorm, RoPE, causal multi-head self-attention, SwiGLU
├── branches.py      # ProposalBranch, CriticBranch, CommitController, CorrectorBranch
├── block.py         # TransformerBlock, VBCTBlock, route-forcing logic, conditional commit, diagnostics
├── model.py         # Decoder-only wrapper supporting model_type="baseline" and model_type="vbct"
├── experiment.py    # Tiny Shakespeare loading, tokenisation, tests, training, evaluation, generation
└── VBCT_Main.ipynb  # End-to-end notebook connecting modules and running the complete experiment
```

### Module Details

* **`config.py`**: Defines and validates model dimensions, route priors, routing temperatures, optimisation settings, and training settings.
* **`layers.py`**: Contains shared building blocks (`RMSNorm`, rotary position embedding, causal multi-head self-attention, and `SwiGLU`).
* **`branches.py`**: Contains `ProposalBranch`, `CriticBranch`, `CommitController`, and `CorrectorBranch`.
* **`block.py`**: Contains `TransformerBlock`, `VBCTBlock`, route-forcing logic, conditional commitment, and diagnostic outputs.
* **`model.py`**: Builds the decoder-only language model (`Embedding → Repeated blocks → Final RMSNorm → Vocabulary head`). The same model wrapper supports `model_type="baseline"` and `model_type="vbct"`.
* **`experiment.py`**: Contains Tiny Shakespeare loading, character tokenisation, batch generation, implementation tests, training, evaluation, checkpointing, and text generation.
* **`VBCT_Main.ipynb`**: Connects the modules and runs the complete experiment.

---

## Prototype Configuration

Both the same-width standard Transformer and VBCT used the following shared settings:

| Setting | Value |
| :--- | ---: |
| **Dataset** | Tiny Shakespeare |
| **Tokenisation** | Character-level |
| **Vocabulary size** | 65 |
| **Training tokens** | 1,003,854 |
| **Validation tokens** | 111,540 |
| **Batch size** | 16 |
| **Context length** | 64 |
| **Residual width** | 128 |
| **Layers** | 4 |
| **Attention heads** | 4 |
| **Head width** | 32 |
| **Proposal FFN width** | 384 |
| **Dropout** | 0.1 |
| **Optimizer** | AdamW |
| **Peak learning rate** | $3 \times 10^{-4}$ |
| **Weight decay** | 0.1 |
| **Gradient clipping** | 1.0 |
| **Training steps** | 3,000 |
| **Evaluation interval** | 250 steps |
| **Seed** | 42 |

VBCT additionally used:

| Setting | Value |
| :--- | ---: |
| **Critic bottleneck** | 32 |
| **Corrector bottleneck** | 64 |
| **Controller bottleneck** | 32 |
| **Initial accept prior** | 0.60 |
| **Initial correct prior** | 0.20 |
| **Initial skip prior** | 0.20 |
| **Initial routing temperature** | 1.5 |
| **Minimum routing temperature** | 0.5 |
| **Initial $\gamma_\ell$** | 1.0 |

---

## Implementation Tests

The test suite checks:

- model imports;
- tensor shapes;
- finite forward values;
- causal masking;
- finite gradients;
- route probabilities summing to one;
- exact initial route priors;
- forced accept;
- forced correction;
- forced skip.

The current implementation reports:

```text
Running implementation tests...
All tests passed.
```

Passing these tests shows that the implementation follows its intended equations mechanically. It does not establish research effectiveness.

---

## Preliminary Results

### Same-Width Comparison

| Model | Parameters | Steps | Best sampled validation loss | Fresh sampled validation loss | Fresh sampled validation PPL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Standard Transformer** | 865,024 | 3,000 | 1.7661 | 1.7867 | 5.9695 |
| **VBCT** | 1,232,016 | 3,000 | 1.7388 | 1.7537 | 5.78 |

VBCT improved the best sampled validation loss by:

$$
1.7661 - 1.7388 = 0.0273.
$$

The approximate relative improvement in validation loss is:

$$
\frac{1.7661 - 1.7388}{1.7661} \approx 1.55\%.
$$

This is a promising preliminary result, but it is not a parameter-matched comparison. VBCT has:

$$
1{,}232{,}016 - 865{,}024 = 366{,}992
$$

additional parameters, corresponding to approximately $42.4\%$ more parameters than the same-width baseline. Therefore, the current comparison cannot determine whether the improvement comes from conditional commitment or additional model capacity.

> **Evaluation Warning:** The reported losses were estimated from randomly sampled validation batches. The best-checkpoint value and fresh evaluation value were calculated using different sampled batches, so small differences are expected. Before formal reporting, both models should be evaluated using identical fixed validation windows or the complete validation split.

---

## Preliminary VBCT Routing Behaviour

The final sampled VBCT route report was:

| Layer | Accept ($G_A$) | Correct ($G_C$) | Skip ($G_S$) | $\cos(P, R)$ |
| ---: | ---: | ---: | ---: | ---: |
| **0** | 0.6248 | 0.2102 | 0.1649 | 0.5149 |
| **1** | 0.5703 | 0.4142 | 0.0155 | 0.3447 |
| **2** | 0.7151 | 0.2830 | 0.0019 | 0.2868 |
| **3** | 0.5352 | 0.4637 | 0.0011 | 0.3596 |

### Initial Interpretation

- No layer collapsed to one route above the current $0.95$ threshold.
- Accept and correction both retained substantial probability.
- Skip remained meaningful in Layer 0, while becoming nearly inactive in Layers 1–3.
- The moderate proposal-correction cosine values suggest that the corrector was not simply copying the proposal direction.

These averages do not yet prove token-wise conditional routing. For example, a mean of `Accept = 0.54` and `Correct = 0.46` could mean:

1. some tokens are strongly accepted while others are strongly corrected; or
2. nearly every token receives the same 54/46 mixture.

Token-level distributions are required to distinguish these cases.

---

## Example Generated Text

### VBCT

```text
ROMEO:
My parth, our trime from this sate thee,
Then this, too soung for think to be than the could
To insweet of the precessions thy man's reed freak--brother speak;
Misting and prison you love of entence;
For it your leastmen, thou hath woose the is help.
```

### Standard Transformer

```text
ROMEO:
O, thou mine in thou heaven your make temple can your my die
Marder, not desper for the world for untanch?
```

Both models learned speaker-name formatting, line breaks, punctuation, word-like character patterns, and Shakespeare-like local structure. Neither sample demonstrates strong long-range coherence. Generated samples are qualitative checks, not evidence that one architecture is better.

---

## What the Current Results Do (and Do Not) Demonstrate

### Demonstrated

1. VBCT can be implemented as a decoder-only causal language model.
2. The implementation passes its mathematical and mechanical tests.
3. VBCT trains stably using next-token loss alone at this scale.
4. Its language-model loss decreases substantially from random initialisation.
5. The proposal and correction routes both receive nontrivial probability.
6. Different layers learn different average route profiles.
7. The corrector does not appear to be a direct copy of the proposal direction.
8. VBCT achieved a lower sampled validation loss than the same-width baseline in one seed.

### Not Demonstrated

- That VBCT outperforms a parameter-matched Transformer;
- That the critic identifies harmful proposals;
- That the correction improves individual token predictions;
- That route decisions vary meaningfully between tokens;
- That accept, correct, and skip have semantic meanings;
- That VBCT improves robustness;
- That VBCT reduces computation;
- That VBCT scales to large language models;
- That VBCT reduces hallucinations or improves reasoning;
- That VBCT is the first architecture involving conditional residual routing.

---

## Running the Project

### Requirements

- Python 3.10 or later;
- PyTorch;
- Google Colab or a local Python environment;
- Optional CUDA-capable GPU.

### Google Colab

Open `VBCT_Main.ipynb` and run the cells in order. The notebook performs environment setup, dataset loading, configuration, model construction, architecture inspection, implementation tests, training, checkpoint loading, evaluation, route analysis, and text generation.

### Building Models

```python
# Build VBCT
config.model_type = "vbct"
model = build_model(config).to(device)

# Build Standard Baseline
config.model_type = "baseline"
model = build_model(config).to(device)
```

All shared experimental settings should remain identical.

---

## Training Objective

The first experiment uses only next-token cross-entropy:

$$
\boxed{
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{LM}}.
}
$$

No route-balance, corruption-detection, entropy, route-imitation, or compute-cost loss is active. This isolates whether the architecture can learn under the standard language-model objective.

---

## Required Next Experiments

### 1. Parameter-Matched Baseline

The immediate next control is a standard Transformer with approximately the same parameter count as VBCT. A first candidate is:

```python
d_model = 128
n_heads = 4
n_layers = 4
d_ff = 624
model_type = "baseline"
```

The exact parameter count must be printed and checked before training. The core comparison should become:

| Model | Approximate parameters | Purpose |
| :--- | ---: | :--- |
| **Standard Transformer, same width** | 865k | Shared-backbone control |
| **Standard Transformer, parameter matched** | $\approx$ 1.23M | Capacity control |
| **Full VBCT** | 1.232M | Proposed mechanism |

### 2. Deterministic Evaluation & Multiple Seeds

- Evaluate every checkpoint on identical validation windows and report validation loss, character-level perplexity, mean over seeds, and standard deviation over seeds.
- Run at least three seeds (currently only `seed = 42` has been run) before interpreting any difference as stable.

### 3. Token-Level Routing & Proposal-Correction Analysis

- Measure mean route probability, route standard deviation, route entropy, argmax route frequency, fraction of tokens with maximum route probability above $0.8$, and route behaviour by layer, token position, and token surprise.
- Report $\cos(P, R)$ alongside $\|P\|$, $\|R\|$, and $\frac{\|R\|}{\|P\|}$, as cosine similarity alone does not reveal whether the correction has enough magnitude to affect the residual stream.

### 4. Proposal-Corruption Experiment

Damage the proposal using controlled Gaussian corruption:

$$
\widetilde{P}^{(\ell)} = P^{(\ell)} + \sigma \operatorname{RMS}\!\left(P^{(\ell)}\right) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I).
$$

As $\sigma$ increases, the hypothesis predicts:

$$
\mathbb{E}[G_A \mid \sigma] \downarrow \qquad \text{and} \qquad \mathbb{E}[G_C \mid \sigma] \uparrow \;\text{ or }\; \mathbb{E}[G_S \mid \sigma] \uparrow.
$$

Define relative loss degradation:

$$
D_\sigma = \frac{\mathcal{L}_\sigma - \mathcal{L}_0}{\mathcal{L}_0}.
$$

The robustness hypothesis predicts:

$$
D_\sigma^{\mathrm{VBCT}} < D_\sigma^{\mathrm{baseline}}.
$$

### 5. Ablations

Required ablations include scalar residual gate, token-wise accept/skip, proposal/correction mixture without critic, random or frozen critic, full VBCT, fixed $\gamma_\ell = 1$, no corrector, and no skip route.

---

## Dense vs. Sparse Routing

The current implementation is dense and does not save computation:

```text
Proposal ──▶ Critic ──▶ Controller ──▶ Corrector (all tokens) ──▶ Soft Weighted Commit
```

A future sparse implementation would use hard routing:

```text
Proposal ──▶ Critic ──▶ Controller
                          ├── Accept:  use P
                          ├── Skip:    use zero
                          └── Correct: execute R only for selected tokens
```

Hard and sparse routing should only be introduced after the dense mechanism is validated.

---

## Research Status, Reproducibility & Disclosures

### Safe Claims Policy

> *We propose VBCT, an experimental decoder-only Transformer that treats the attention-plus-FFN residual update as a proposal and applies critic-guided accept/correct/skip routing before residual commitment. A small character-level prototype trains successfully and achieved a lower sampled validation loss than a same-width standard Transformer in one seed. Parameter-matched baselines, deterministic evaluation, multiple seeds, ablations, and controlled corruption experiments remain necessary.*

Avoid unsupported claims such as *"VBCT beats GPT,"* *"VBCT is better than Transformers,"* *"VBCT fixes hallucinations,"* *"The critic detects incorrect reasoning,"* *"VBCT verifies truth,"* *"VBCT reduces computation,"* *"VBCT is proven robust,"* or *"VBCT is definitively the first architecture of its kind."* A formal prior-art review must precede a strong novelty claim.

### Reproducibility Checklist

Every reported run should include model type, full configuration, parameter count, random seed, dataset source and version, tokeniser, train-validation split, optimisation steps, optimiser settings, learning-rate schedule, routing-temperature schedule, checkpoint-selection method, evaluation method, hardware, PyTorch version, training duration, peak GPU memory, tokens per second, final checkpoint, and raw training log. Always distinguish among best sampled, fresh sampled, fixed-window, and full-validation loss.

### AI Assistance Disclosure

AI assistance was used for mathematical explanation, code scaffolding, implementation review, test design, and documentation. Scientific responsibility remains with the human researcher. Any paper, preprint, thesis, or formal report should disclose AI assistance according to the relevant institution’s or publication venue’s policy.

---

## Citation & Licence

### Citation

Until a versioned preprint or archived release exists, cite the repository using its URL and commit hash:

```bibtex
@misc{vbct_prototype,
  author       = {Gaurav Singh},
  title        = {Verify-Before-Commit Transformer: Experimental Research Prototype},
  year         = {2026},
  howpublished = {\url{https://github.com/gaurav-singh-xyz/vbct}},
  note         = {Commit: <commit-hash>}
}
```

A future release should include a `CITATION.cff` file and, if appropriate, an archived DOI.

### Licence

Add a licence before public release (e.g., **MIT**, **Apache-2.0**, or **GPL-3.0**).

---

## Roadmap

- [x] Implement shared Transformer layers.
- [x] Implement Proposal Branch.
- [x] Implement Critic Branch.
- [x] Implement Corrector Branch.
- [x] Implement Commit Controller.
- [x] Assemble complete VBCT block.
- [x] Add forced-route tests.
- [x] Add causality and gradient tests.
- [x] Train first Tiny Shakespeare VBCT prototype.
- [x] Train same-width standard Transformer baseline.
- [ ] Add deterministic validation.
- [ ] Train parameter-matched Transformer.
- [ ] Run at least three seeds.
- [ ] Add token-level route analysis.
- [ ] Add proposal and correction norm diagnostics.
- [ ] Run proposal-corruption experiments.
- [ ] Run component ablations.
- [ ] Conduct a formal prior-art review.
- [ ] Test hard routing.
- [ ] Test actual sparse correction execution.

---

## Current Conclusion

VBCT is a working research prototype, not a validated replacement for standard Transformers.

- **Answered:** *Can a proposal–critic–corrector–controller Transformer be implemented and trained using ordinary next-token loss?* **Yes, at small character-level scale.**
- **Next decisive question:** *Does VBCT retain its advantage against a parameter-matched Transformer under deterministic, multi-seed evaluation, and does it respond meaningfully to damaged proposals?*
