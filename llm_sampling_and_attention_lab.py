# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy==2.1.3",
#     "matplotlib==3.9.2",
# ]
# ///

import marimo

__generated_with = "0.10.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Interactive LLM Sampling & Self-Attention Explorer

        This interactive **marimo** notebook supports coursework and independent ML research on
        open-weight reasoning models (such as DeepSeek / Qwen architectures):

        1. **Temperature & Nucleus (Top-p) / Top-k Sampling**: inspect how decoding hyperparameters
           reshape next-token probabilities, Shannon entropy, and effective perplexity.
        2. **Scaled Dot-Product Self-Attention**: visualize how head dimension scaling ($1/\sqrt{d_k}$)
           and causal masking govern token-to-token attention weights.
        """
    )
    return


@app.cell
def _(mo):
    temperature = mo.ui.slider(0.1, 2.0, step=0.05, value=0.7, label="Temperature (T)")
    top_p = mo.ui.slider(0.1, 1.0, step=0.05, value=0.9, label="Top-p (Nucleus)")
    top_k = mo.ui.slider(1, 8, step=1, value=6, label="Top-k")
    mo.vstack([
        mo.md("## 1. Decoding Distribution Controls"),
        mo.hstack([temperature, top_p, top_k], justify="start"),
    ])
    return temperature, top_k, top_p


@app.cell
def _(mo, np, plt, temperature, top_k, top_p):
    tokens = ["theorem", "proof", "gradient", "matrix", "attention", "entropy", "vector", "token"]
    logits = np.array([4.35, 3.70, 3.05, 2.25, 1.65, 1.05, 0.45, -0.15], dtype=float)

    scaled = logits / float(temperature.value)
    shifted = scaled - np.max(scaled)
    raw_probs = np.exp(shifted) / np.sum(np.exp(shifted))

    order = np.argsort(-raw_probs)
    keep_mask = np.zeros_like(raw_probs, dtype=bool)
    cum = 0.0
    for rank, idx in enumerate(order):
        if rank >= int(top_k.value):
            break
        keep_mask[idx] = True
        cum += raw_probs[idx]
        if cum >= float(top_p.value):
            break

    filtered = np.where(keep_mask, raw_probs, 0.0)
    filtered = filtered / np.sum(filtered)
    entropy_bits = float(-np.sum(np.where(filtered > 0, filtered * np.log2(filtered), 0.0)))
    perplexity = float(2.0 ** entropy_bits)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(tokens))
    colors = ["#2563eb" if k else "#cbd5e1" for k in keep_mask]
    ax.bar(x, filtered, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(tokens, rotation=20, ha="right")
    ax.set_ylabel("Renormalized Probability")
    ax.set_ylim(0, min(1.05, max(0.35, float(np.max(filtered)) * 1.25)))
    ax.set_title(f"Filtered Next-Token Distribution (H={entropy_bits:.2f} bits, PPL={perplexity:.2f})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    rows = [
        {
            "Token": tok,
            "Raw Logit": round(float(lg), 2),
            "Base Softmax": round(float(rp), 4),
            "Kept": "Yes" if bool(kp) else "No",
            "Final Prob": round(float(fp), 4),
        }
        for tok, lg, rp, kp, fp in zip(tokens, logits, raw_probs, keep_mask, filtered)
    ]

    mo.vstack([
        mo.md(
            f"**Active Tokens:** `{int(np.sum(keep_mask))}/{len(tokens)}` | "
            f"**Entropy:** `{entropy_bits:.3f} bits` | **Effective Perplexity:** `{perplexity:.2f}`"
        ),
        fig,
        mo.ui.table(rows),
    ])
    return


@app.cell
def _(mo):
    head_dim = mo.ui.slider(4, 128, step=4, value=32, label="Head Dimension (d_k)")
    causal_mask = mo.ui.checkbox(value=True, label="Apply Causal Mask")
    seed_slider = mo.ui.slider(0, 20, step=1, value=7, label="Random Seed")
    mo.vstack([
        mo.md("## 2. Scaled Dot-Product Self-Attention"),
        mo.hstack([head_dim, seed_slider, causal_mask], justify="start"),
    ])
    return causal_mask, head_dim, seed_slider


@app.cell
def _(causal_mask, head_dim, mo, np, plt, seed_slider):
    seq_tokens = ["<bos>", "Prove", "that", "softmax", "is", "shift", "invariant"]
    n_tok = len(seq_tokens)
    dk = int(head_dim.value)
    rng = np.random.default_rng(int(seed_slider.value))
    Q = rng.standard_normal((n_tok, dk))
    K = rng.standard_normal((n_tok, dk))

    scores = (Q @ K.T) / np.sqrt(float(dk))
    if causal_mask.value:
        upper = np.triu(np.ones((n_tok, n_tok), dtype=bool), k=1)
        scores = np.where(upper, -1e9, scores)

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn = attn / np.sum(attn, axis=-1, keepdims=True)

    fig_attn, ax_attn = plt.subplots(figsize=(5.5, 4.4))
    im = ax_attn.imshow(attn, cmap="viridis", vmin=0.0, vmax=1.0)
    ax_attn.set_xticks(range(n_tok))
    ax_attn.set_yticks(range(n_tok))
    ax_attn.set_xticklabels(seq_tokens, rotation=30, ha="right")
    ax_attn.set_yticklabels(seq_tokens)
    ax_attn.set_xlabel("Key Token")
    ax_attn.set_ylabel("Query Token")
    ax_attn.set_title(f"Attention Weights (d_k={dk}, causal={causal_mask.value})")
    fig_attn.colorbar(im, ax=ax_attn, fraction=0.046, pad=0.04)
    fig_attn.tight_layout()

    mo.vstack([
        mo.md(f"**Mean Row Entropy:** `{float(np.mean(-np.sum(np.where(attn > 1e-12, attn * np.log2(attn), 0.0), axis=-1))):.3f} bits`"),
        fig_attn,
    ])
    return


if __name__ == "__main__":
    app.run()
