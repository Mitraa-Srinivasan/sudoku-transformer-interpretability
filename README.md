# Sudoku Transformer: Looped vs. Standard Architectures, with Mechanistic Interpretability

A from-scratch comparison of transformer architectures on Sudoku-solving, built to test whether **recurrent computation (looping) helps a transformer "reason" better than simply stacking more layers** — and then opened up with interpretability tools to see *why*.

## Motivation

Sudoku is a clean testbed for studying reasoning in transformers: it requires satisfying row/column/box constraints simultaneously, has a verifiable ground truth, and is small enough to train from scratch and fully interpret. The core question: does giving a transformer the same small block of weights multiple passes (looping) produce better constraint-satisfaction behavior than a deeper, single-pass standard transformer with a comparable parameter budget?

## Architectures compared

1. **Looped Transformer** — a shared transformer block applied iteratively (multiple "thinking" passes over the same weights), with 3D positional encodings (row/col/box) and a confidence-based iterative solver that refines low-confidence cells across iterations
2. **Standard Transformer** — single-pass, 4-layer, 2D positional encoding, same parameter budget for fair comparison

## Results

| Architecture | Val Accuracy (per-cell) | Notes |
|---|---|---|
| **Looped Transformer** | **90.3%** | 81/81 cells correct on inference sample; iterative refinement clearly helps |
| Standard Transformer | 77.2% | Plateaus earlier; struggles with cells deep inside constraint chains |

The looped architecture's advantage shows up most clearly on cells that require multi-step constraint propagation — exactly where you'd expect "more thinking time" to matter.

## Interpretability (Section 2.5)

To understand *why* looping helps, every analysis below was run twice on the same held-out puzzle: **once with random (untrained) weights, once with trained weights** — isolating what training actually changes, not just what the architecture does by default.

- **Logit lens** — projecting intermediate hidden states through the final output head, to read the model's "opinion" at each layer/iteration before it finishes computing
- **Shannon entropy** per cell — confidence/uncertainty at each stage
- **KL divergence from ground truth** — how close the model's predicted distribution is to certainty on the correct digit, per iteration
- **Attention heatmaps** — checked for emergent row/column/box structure in attention patterns
- **Per-layer logit-lens accuracy** (standard transformer) — used to locate which layer does the heavy lifting

Key finding: in the looped model, entropy visibly drops and logit-lens accuracy visibly rises across iterations on the *same* shared weights — direct evidence that the extra passes are doing real constraint-resolution work, not just adding noise.

## Failed experiments (kept intentionally)

Not every variant worked, and I kept the negative results because they're informative:
- A reduced-capacity variant (`d_model=32`, fewer layers) plateaued around 65% and several runs collapsed to predicting a single repeated digit across the whole board — a clear case of the model finding a low-loss degenerate solution rather than learning the task. This shaped the final architecture and parameter choices used in the main comparison.

## Stack

`PyTorch 2.7.1` (CUDA 11.8) · `nnsight` (interpretability) · `matplotlib` / `seaborn` (visualization)

## What I'd explore next

- Test whether looped models trained on Sudoku transfer any "iterative reasoning" inductive bias to a structurally different constraint task (e.g. graph coloring)
- Scale the loop count further to see where returns diminish
- Try training the loop count itself as a learned, adaptive parameter (similar in spirit to adaptive computation time)
