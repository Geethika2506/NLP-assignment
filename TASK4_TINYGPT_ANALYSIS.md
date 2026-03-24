# Task 4: TinyGPT Architecture & Design Questions

## TinyGPT Implementation ✅

TinyGPT is complete with all components fully implemented:

### Model Structure
```python
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, context_length, n_layers):
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        self.blocks = nn.Sequential(*[
            DecoderBlock(d_model, context_length) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)  # ← Language modeling head
```

### Forward Pass
```python
def forward(self, idx, targets=None):
    tok_emb = self.token_embedding(idx)
    pos = torch.arange(T, device=idx.device)
    pos_emb = self.position_embedding(pos)
    x = tok_emb + pos_emb
    x = self.blocks(x)              # DecoderBlocks (causal masking)
    x = self.ln_f(x)
    logits = self.lm_head(x)        # Project to vocab
    
    if targets is not None:
        loss = F.cross_entropy(logits_flat, targets_flat)
    return logits, loss
```

### Generation Methods
- ✅ `generate_greedy()` — Argmax at each step
- ✅ `generate_temperature()` — Sampling with temperature control
- ✅ `generate_top_k()` — Top-k filtering + sampling

---

## Comparison with TinyBERT and TinyBART

### Side-by-Side Architecture

```
BERT (Encoder-Only):
┌────────────────────────────────────────┐
│ Input: "understanding text"            │
│        ↓                               │
│ Token + Position Embeddings            │
│        ↓                               │
│ EncoderBlocks(causal=False) ×N         │
│        │  (bidirectional attention)    │
│        ↓                               │
│ Layer Norm                             │
│        ↓                               │
│ Classification Head                    │
│        (linear: d_model → n_classes)   │
│        ↓                               │
│ Output: class logits [batch, C]        │
└────────────────────────────────────────┘

GPT (Decoder-Only):
┌────────────────────────────────────────┐
│ Input: "generating text"               │
│        ↓                               │
│ Token + Position Embeddings            │
│        ↓                               │
│ DecoderBlocks(causal=True) ×N          │
│        │  (causal masking)             │
│        ↓                               │
│ Layer Norm                             │
│        ↓                               │
│ Language Modeling Head                 │
│        (linear: d_model → vocab_size)  │
│        ↓                               │
│ Output: next token logits [B, T, V]    │
└────────────────────────────────────────┘

BART (Encoder-Decoder):
┌────────────────────────────────────────┐
│ Source: "hello world"                  │
│        ↓                               │
│ EncoderBlocks(causal=False) ×N         │
│        │  (frozen after encoding)       │
│        ↓                               │
│ encoder_out                            │
│        ↓                               │
│ Target: "bonjour"                      │
│        ↓                               │
│ DecoderBlocks(causal=True,             │
│  cross-attn to encoder_out) ×N         │
│        ↓                               │
│ Language Modeling Head                 │
│        (linear: d_model → vocab_size)  │
│        ↓                               │
│ Output: "monde"                        │
└────────────────────────────────────────┘
```

---

## Question 1: What Makes GPT Decoder-Only Rather Than Encoder-Only?

### The Critical Architectural Choice: Causal Masking

The ONE architectural change that makes GPT decoder-only is:

```
DecoderBlock initialization:
  self.self_attn = AttentionHead(d_model, context_length, causal=True)
                                                          ↑
                                                   KEY DIFFERENCE!

vs. EncoderBlock:
  self.self_attn = AttentionHead(d_model, context_length, causal=False)
                                                          ↑
```

### How Causal Masking Changes Everything

**In AttentionHead.forward():**
```python
def forward(self, x, context=None):
    Q = self.query(x)
    K = self.key(context if context else x)
    V = self.value(context if context else x)
    
    scores = Q @ K.T / sqrt(d)  # [batch, T, T]
    
    if self.causal:
        # DECODER: Mask future positions
        scores = scores.masked_fill(self.tril[:T, :T] == 0, -inf)
        # Result: attention_weights[:, :, t] only on positions 0...t
        
    else:
        # ENCODER: No masking
        # Result: attention_weights[:, :, :] can access all positions
```

### Attention Patterns Comparison

**BERT (Bidirectional — `causal=False`):**
```
Position 0 can see:  all positions [0, 1, 2, 3, ...]
Position 1 can see:  all positions [0, 1, 2, 3, ...]
Position 2 can see:  all positions [0, 1, 2, 3, ...]

Attention matrix:
┌─────────────────────┐
│ ■ ■ ■ ■ ■ ■ ■ ■    │  Row 0: full attention
│ ■ ■ ■ ■ ■ ■ ■ ■    │  Row 1: full attention
│ ■ ■ ■ ■ ■ ■ ■ ■    │  Row 2: full attention
│ ■ ■ ■ ■ ■ ■ ■ ■    │  Row 3: full attention
└─────────────────────┘
   0 1 2 3 4 5 6 7
   
Dense rectangle = bidirectional access
```

**GPT (Causal — `causal=True`):**
```
Position 0 can see:  position [0]
Position 1 can see:  positions [0, 1]
Position 2 can see:  positions [0, 1, 2]
Position 3 can see:  positions [0, 1, 2, 3]

Attention matrix:
┌─────────────────────┐
│ ■ ○ ○ ○ ○ ○ ○ ○    │  Row 0: only position 0
│ ■ ■ ○ ○ ○ ○ ○ ○    │  Row 1: positions 0-1
│ ■ ■ ■ ○ ○ ○ ○ ○    │  Row 2: positions 0-2
│ ■ ■ ■ ■ ○ ○ ○ ○    │  Row 3: positions 0-3
└─────────────────────┘
   0 1 2 3 4 5 6 7
   
Lower triangular = causal (past only)
● = attended to, ○ = masked out
```

### Why This Single Change Makes It Decoder-Only

**With causal masking:**
1. ✓ Can generate left-to-right sequentially (position T generated from T-1)
2. ✓ Respects autoregressive decomposition: P(seq) = ∏P(t_i | t_<i)
3. ✓ At inference time, position T can be computed before position T+1 exists
4. ✓ Perfect for next-token prediction (language modeling)

**Without causal masking (like BERT):**
1. ✗ Can't generate sequentially (would need all tokens at once)
2. ✗ Violates autoregressive constraint
3. ✗ At inference time, can't use future tokens (they don't exist yet!)
4. ✗ Forces you to do classification on the full sequence

### Code Evidence

```python
# TinyGPT uses DecoderBlock:
self.blocks = nn.Sequential(*[
    DecoderBlock(d_model, context_length) for _ in range(n_layers)
])

# DecoderBlock has:
self.self_attn = AttentionHead(d_model, context_length, causal=True)
                                                        ↑ ONLY DIFFERENCE!

# vs. TinyBERT uses EncoderBlock:
self.blocks = nn.Sequential(*[
    EncoderBlock(d_model, context_length) for _ in range(n_layers)
])

# EncoderBlock has:
self.self_attn = AttentionHead(d_model, context_length, causal=False)
                                                        ↑ False = bidirectional
```

---

## Question 2: Why Language Modeling Head Instead of Classification Head?

### The Task Changes, So the Head Changes

**TinyBERT (Classification):**
```python
self.classifier = nn.Linear(d_model, n_classes)
```
- Input: pooled representation of entire sequence
- Output: single label for that sequence
- Task: "Does this text contain 'a'?" → Yes/No (2 classes)

**TinyGPT (Language Modeling):**
```python
self.lm_head = nn.Linear(d_model, vocab_size)
```
- Input: hidden state at EACH token position
- Output: probability distribution over vocabulary AT EACH POSITION
- Task: "Given context, predict the next token" → which of 34 characters comes next?

### Architectural Differences

```
BERT Classification Head:
┌─────────────────────────────────────┐
│ Sequence: [token_0, token_1, ..., token_T]
│              ↓         ↓                ↓
│ [enc] Block 1 - Block 2 - ... - Block N
│              ↓         ↓                ↓
│     [h_0, h_1, ..., h_T]
│              ↓
│     Average pooling → [batch, d_model]
│              ↓
│     Linear(d_model, n_classes)
│              ↓
│     [batch, 2]  ← Single class label
│
│ Loss: cross_entropy(logits, label)
└─────────────────────────────────────┘

GPT Language Modeling Head:
┌─────────────────────────────────────┐
│ Sequence: [token_0, token_1, ..., token_T]
│              ↓         ↓                ↓
│ [dec] Block 1 - Block 2 - ... - Block N
│              ↓         ↓                ↓
│     [h_0, h_1, ..., h_T]
│              ↓         ↓                ↓
│ Linear(d_model, vocab_size) applied to EACH position
│              ↓         ↓                ↓
│ [batch, T, vocab_size]  ← Logits for each position
│
│ Loss: cross_entropy(
│         logits[:, :, :].view(-1, vocab_size),
│         targets[:, :].view(-1)
│       )
└─────────────────────────────────────┘
```

### Why These Different Heads?

| Aspect | BERT | GPT |
|--------|------|-----|
| **Input to head** | [batch, d_model] pooled | [batch, T, d_model] per-position |
| **Output shape** | [batch, n_classes] | [batch, T, vocab_size] |
| **Loss computed on** | One label per sequence | T targets (one per token) |
| **Task** | Sequence classification | Next-token prediction |

### Code Comparison

```python
# TinyBERT
pooled = x.mean(dim=1)                      # [batch, d_model]
logits = self.classifier(pooled)            # [batch, n_classes]

loss = F.cross_entropy(logits, targets)     # targets: [batch]


# TinyGPT
x = self.blocks(x)                          # [batch, T, d_model]
x = self.ln_f(x)
logits = self.lm_head(x)                    # [batch, T, vocab_size]

B, T, V = logits.shape
logits_flat = logits.view(B*T, V)           # [batch*T, vocab_size]
targets_flat = targets.view(B*T)            # [batch*T]
loss = F.cross_entropy(logits_flat, targets_flat)
```

### Why This Reflects the Task

**BERT = Sequence-level task:**
- "Does this sentence contain word 'a'?" → Single answer
- Need to understand the whole sequence
- Pool all information into one representation
- One classification head sufficient

**GPT = Token-level task:**
- "What's the next character?" → Different at each position
- Each position has its own prediction
- Each token position needs its own output distribution
- Per-position language modeling head needed

---

## Question 3: Why Next-Token Prediction Works with Causal Masking But Not Bidirectional Attention?

### The Fundamental Incompatibility

**Next-token prediction requires:** Predicting token at position T given ONLY tokens 0...T-1

**Bidirectional attention provides:** Access to ALL tokens 0...context_length (including future)

These are fundamentally incompatible!

### Mathematical Explanation

**With Causal Masking (GPT - ✓ Compatible):**

```
Training step at position T:
  Input: [token_0, token_1, ..., token_{T-1}, token_T]
  
  Attention at position T:
    Q_T @ keys[0:T] = only attends to 0...T-1  ✓
    
  Prediction: P(token_T | token_0...token_{T-1})  ✓
  Target: token_T
  Loss: cross_entropy(logits_T, token_T)
  
  ✓ Information flow is CAUSAL
    - Position T only influenced by positions 0...T-1
    - Matches next-token prediction task

Inference/generation step:
  Generated so far: [token_0, ..., token_{T-1}]
  
  Attention at position T:
    Q_T @ keys[0:T] = only attends to 0...T-1  ✓
    
  Predict: next token from [0...T-1]  ✓
  Append to sequence
  Increment T
  
  ✓ Training and inference have same distribution!
```

**With Bidirectional Attention (BERT - ✗ Incompatible):**

```
Training step at position T:
  Input: [token_0, token_1, ..., token_{T-1}, token_T, ..., token_N]
  
  Attention at position T:
    Q_T @ keys[0:N] = attends to EVERYTHING including T+1, T+2, ...  ✗
    
  Prediction: P(token_T | token_0...token_N)  ✗
  Target: token_T
  
  ✗ Information LEAKAGE from future!
    - Position T influenced by positions T+1, T+2, ...
    - VIOLATES next-token prediction task

Inference/generation step:
  Generated so far: [token_0, ..., token_{T-1}]
             [ nothing yet]: [?, ?, ?, ...]
  
  Attention at position T:
    Q_T @ keys[0:T-1, undefined, undefined, ...]
    
    PROBLEM: No keys for positions T+1, T+2, ... (don't exist yet!)
    
  ✗ Can't generate left-to-right
  ✗ Distribution shift: training saw future, inference doesn't
```

### The Core Problem

```
BIDIRECTIONAL ATTENTION + NEXT-TOKEN PREDICTION = CONTRADICTION

Training:
  Position T sees: [0, 1, ..., T-1, T, T+1, ..., N]
                                          ↑
                                    Position T CAN see its target!
                                    
  Learns: "use token_{T+1} to predict token_T"  ← CHEATING!

Inference (generation mode):
  Position T tries to see: [0, 1, ..., T-1, T, T+1?, T+2?]
                                              ↑
                                    These don't exist yet!
                                    
  DISTRIBUTION MISMATCH!
  Model was trained to use information it can't access now.
```

### Why Causal Masking Solves This

```
CAUSAL MASKING ENFORCES PROPER AUTOREGRESSIVE DECOMPOSITION:

P(token sequence) = P(t_1) × P(t_2 | t_1) × ... × P(t_n | t_1...t_{n-1})
                    ↑        ↑                      ↑
                    Only     Only depends on      Respects
                    token_1  previous tokens      causality!

With causal masking:
  Training position T: learns P(t_T | t_0...t_{T-1})
  Inference position T: uses P(t_T | t_0...t_{T-1})
  
  ✓ PERFECT MATCH! No distribution shift.
```

### Concrete Example: Character-Level Prediction

**With causal masking (GPT - works):**
```
Training sequence: "natural"
Position T=0: predict 'n' from []          → P(n | ∅)
Position T=1: predict 'a' from [n]         → P(a | n)
Position T=2: predict 't' from [n,a]       → P(t | n,a)
Position T=3: predict 'u' from [n,a,t]     → P(u | n,a,t)
...

Inference (generation from "n"):
Position T=0: have [n]
Position T=1: predict next from [n]        → P(a | n) ✓ matches training!
Position T=2: predict next from [n,a]      → P(t | n,a) ✓ matches training!
Position T=3: predict next from [n,a,t]    → P(u | n,a,t) ✓ matches training!
```

**With bidirectional attention (BERT - doesn't work):**
```
Training sequence: "natural"
Position T=0: predict 'n' from [n,a,t,u,r,a,l] ← FUTURE DATA!
Position T=1: predict 'a' from [n,a,t,u,r,a,l] ← FUTURE DATA!
Position T=2: predict 't' from [n,a,t,u,r,a,l] ← FUTURE DATA!
...

Inference (generation from "n"):
Position T=0: have [n]
Position T=1: try to predict from [n,?,?,?,?,?,?]
             ✗ No future tokens!
             ✗ Model was trained with them!
             ✗ DISTRIBUTION MISMATCH!
```

### Why One Works and One Doesn't

| Aspect | Causal (GPT) | Bidirectional (BERT) |
|--------|--------------|---------------------|
| **Training attention** | Positions 0...T only | All positions 0...N |
| **Inference attention** | Tokens 0...T only | Can't access future! |
| **Distribution match** | ✓ Training = Inference | ✗ Training ≠ Inference |
| **Task compatibility** | ✓ Next-token prediction | ✗ Sequence classification |
| **Autoregressive valid** | ✓ Respects factorization | ✗ Violates factorization |

---

## Summary: The Design Principles

### Single Key Difference Between Decoder and Encoder

```python
# That ONE line determines everything:
causal=True   # → Decoder (GPT) → Language modeling → Next-token prediction
causal=False  # → Encoder (BERT) → Classification → Whole-sequence understanding
```

### Consequences of This Choice

| Consequence | Causal=True | Causal=False |
|-------------|-------------|--------------|
| Attention pattern | Lower triangular | Dense rectangle |
| Can see future? | No | Yes |
| Good for generation? | ✓ Yes | ✗ No |
| Good for classification? | ✗ No | ✓ Yes |
| Head needed | Vocab projection | Pooling + classifier |
| Training=Inference? | ✓ Yes | ✓ Yes (but different task) |
| Autoregressive? | ✓ Yes | ✗ No |

### TinyGPT Implementation Confirms This

```python
class TinyGPT:
    def __init__(self, ...):
        self.blocks = nn.Sequential(*[
            DecoderBlock(causal=True)  # ← The key choice
            for _ in range(n_layers)
        ])
        self.lm_head = nn.Linear(d_model, vocab_size)  # ← Per-token output
    
    def forward(self, idx, targets=None):
        logits = self.lm_head(x)  # [batch, T, vocab_size]
        # Next-token prediction loss
        loss = F.cross_entropy(logits_flat, targets_flat)
```

Every component of TinyGPT follows logically from the decision to use `causal=True`.
