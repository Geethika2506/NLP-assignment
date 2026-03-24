# Transformer Activity — All Tasks Q&A

---

## Task 1: Choose Hyperparameters

**Values chosen:**
```python
batch_size = 8        context_length = 32
d_model = 64          n_layers = 2          learning_rate = 1e-3
```

**Q1: Which hyperparameters change model capacity vs. training behavior?**

| Model Capacity (what the model *can* learn) | Training Behavior (how it learns) |
|---------------------------------------------|-----------------------------------|
| `d_model` — width of representations | `batch_size` — samples per step |
| `n_layers` — depth of processing | `learning_rate` — step size |
| `context_length` — max dependency range | |

**Q2: Why does context length matter differently for BERT vs GPT?**

- **BERT** processes the whole input at once → context must fit the entire document.
- **GPT** generates one token at a time → context is a sliding window over past tokens. It can generate sequences longer than its context, but forgets anything that slides out.

**Q3: What trade-off appears when increasing d_model or n_layers?**

More capacity = better pattern learning, but also more parameters = slower training, more memory, and risk of **overfitting** on small datasets. Our 16K-character corpus works well with small settings (64 dim, 2 layers). A bigger model would memorize rather than generalize.

---

## Task 2: The Attention Mechanism

**Q1: Disable causal masking in GPT — compare outputs.**

| | With Causal Masking | Without Causal Masking |
|---|---|---|
| Output | `"models andingenguage. Trme model models candelstist trand trend..."` | `"me me medels andelsterant cterant t terers t tintint tintint"` |
| Repetition | Low — each token based only on past | High — "me me", "tintint tintint" loops |
| Why | Can only see past → fresh prediction each step | Can see future positions → copies its own predictions → feedback loop |

**Two concrete differences:**
1. Without masking, exact token repetitions appear (feedback loops).
2. Without masking, diversity drops because the model "echoes" itself.

---

## Task 3: Complete the Three Block Types

All blocks use the same residual pattern: `x = x + sublayer(LayerNorm(x))`

```
EncoderBlock:        self-attention (bidirectional) → feedforward
DecoderBlock:        self-attention (causal)        → feedforward
EncoderDecoderBlock: self-attention (causal) → cross-attention → feedforward
```

**Q1: Which version behaves autoregressively and why?**

- **With causal masking** = autoregressive. Token T only sees tokens 0…T−1, so each prediction depends only on the past — matching how generation works.
- **Without causal masking** = not autoregressive. Token T sees all positions including future, which don't exist during generation → causes repetition loops.

**Q2: Where does source information enter the encoder-decoder block?**

In the **cross-attention layer**. The decoder's query attends to the encoder's keys and values:
```
Q = from decoder (target)
K, V = from encoder (source)  ← source info enters here
```
Each target position selectively reads from relevant source positions.

**Q3: Why is cross-attention not needed in BERT or GPT?**

- **BERT**: One input sequence — bidirectional self-attention already sees everything. Nothing to "cross" with.
- **GPT**: One input stream (prompt + generated tokens) — no separate encoder to attend to.
- **BART**: Two sequences (source → target), so the decoder needs cross-attention to access the encoder's output.

---

## Task 4: TinyGPT Architecture

**Q1: What makes GPT decoder-only?**

One setting: `causal=True` in attention. This masks future positions, making each token depend only on past tokens — enabling left-to-right generation.

**Q2: Why a language modeling head instead of classification?**

| BERT (classification) | GPT (language modeling) |
|---|---|
| Pool sequence → one vector → predict one label | Keep all positions → predict next token at each position |

Different tasks need different output shapes.

**Q3: Why is next-token prediction compatible with causal masking but not bidirectional?**

- **Causal (GPT)**: Training sees only past. Generation sees only past. **Same conditions → works.**
- **Bidirectional (BERT)**: Training sees past AND future. Generation has no future yet. **Mismatch → breaks.**

---

## Task 5: Decoding Strategies

**Q1: How does temperature affect sampling?**

Temperature scales logits before softmax: `probs = softmax(logits / T)`

| Temp 0.5 (conservative) | Temp 1.5 (creative) |
|---|---|
| `"models will agerad lod land loterk"` | `"me.vig terby se, tisfd, nes ook"` |
| Sharp distribution → picks likely tokens | Flat distribution → picks random tokens |
| More coherent, more repetitive | More diverse, mostly nonsense |

**Q2: What problem does top-k sampling solve?**

Without top-k, low-probability junk tokens sometimes get sampled, breaking coherence. Top-k keeps only the k most likely tokens and zeros out the rest → diversity among good tokens, no garbage.

**Q3: Can BERT generate text like GPT?**

No. BERT was trained seeing full context (bidirectional). At generation time, future tokens don't exist yet. This train/test mismatch means BERT's predictions are unreliable for sequential generation.

---

## Task 6: GPT Demo & Reflection

**Training results:**
```
Step   0: loss 3.69 (random)
Step 100: loss 2.24 (learning)
Step 200: loss 1.94 (converging)
Step 300: loss 1.51 (converged, no overfitting)
```

**Generated outputs** (prompt: `"Natural language "`):
```
Greedy:     "models andingenguage. Trme model models candelstist trand trend trand trtingure."
Temp 0.5:   "models will agerad lod land loterk. A the trarand next four."
Temp 1.5:   "me.vig terby se, tisfd, nes ook. Nvy w leractudtingdid hasd cho prtellisic tatg"
Top-k (5):  "foudie. It fiand tr tictistin trend chachers, stuctisis wor. Otr. Otutrangers me"
```

**Q1: Most coherent vs. most diverse?**

- **Most coherent:** Greedy / Temp 0.5 — produce recognizable word fragments ("models", "language").
- **Most diverse:** Temp 1.5 — every token is different, no repetition, but mostly nonsense.

**Q2: Does lower validation loss mean more interesting generations?**

**No — the opposite.** Lower loss = more confident = more predictable and repetitive. The sweet spot is moderate temperature (0.8–1.2) to balance coherence and creativity.

**Q3: What errors remain after training?**

| Error Type | Example | Cause |
|---|---|---|
| Fake words | "andingenguage", "loterk" | Corpus too small to learn real words |
| Repetition loops | "trand trand trand" | Greedy picks same high-prob token repeatedly |
| Bad grammar | "A the trarand next" | Not enough data to learn syntax |
| Lost topic | Output drifts from prompt | Small hidden dim can't retain context |
| Wrong punctuation | "me.vig terby" | Learned frequency but not placement rules |

**Root cause for all:** Scale. Our model has 50K parameters on 16K characters. GPT-2 has 117M parameters on 40GB. The architecture is correct — it just needs more data and capacity.

---

## Key Takeaways

1. **One setting (`causal=True`) separates BERT from GPT** — bidirectional understanding vs. autoregressive generation.
2. **Cross-attention exists only when there are two sequences** (encoder-decoder like BART).
3. **Temperature controls coherence vs. diversity**; top-k prevents sampling garbage tokens.
4. **Lower loss ≠ better generation** — it means more predictable, not more interesting.
5. **All remaining errors are scale problems**, not architecture problems.
