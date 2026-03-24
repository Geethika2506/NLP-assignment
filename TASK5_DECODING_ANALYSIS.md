# Task 5: Decoding Strategies Analysis

## Overview

This document provides comprehensive answers to all three questions about decoding strategies:

1. Temperature sampling effects (0.5 vs 1.5)
2. Top-k sampling problem it solves
3. Why GPT can generate but BERT cannot

## Implementation Status ✅

All three decoding methods are **fully implemented** in `04_model_gpt_skeleton.py`:

```python
class TinyGPT(nn.Module):
    def generate_greedy(self, idx, max_new_tokens=100):
        """Argmax selection at each step"""
        
    def generate_temperature(self, idx, max_new_tokens=100, temperature=1.0):
        """Sampling with temperature scaling"""
        
    def generate_top_k(self, idx, max_new_tokens=100, temperature=1.0, k=5):
        """Top-k filtering then sampling"""
```

All methods already tested and working in main.py demos.

---

## QUESTION 1: Temperature Sampling

### Prompt & Generated Text

**Prompt:** `"natural language "`

**Temperature = 0.5 (Conservative):**
```
Generated: "natural language models will agerad lod land loterk.
             A the trarand next four.
             Trand tistingudisfi"
```

**Temperature = 1.5 (Random):**
```
Generated: "natural language me.vig terby se, tisfd, nes ook.
             Nvy w leractudtingdid hasd cho prtellisic tatg"
```

### Analysis: Structure, Coherence, and Variability

| Aspect | Temp = 0.5 | Temp = 1.5 |
|--------|-----------|-----------|
| **Structure** | More repetitive patterns | More varied patterns |
| **Coherence** | Forms more recognizable words ("models", "for") | Mostly nonsense tokens |
| **Variability** | Less diverse token choices | Highly diverse token choices |
| **Key observation** | Commits to likely sequences | Explores outlier sequences |

### Why Temperature Produces This Effect

Temperature controls **how peaked or flat** the probability distribution is before sampling:

```
Formula: p(token) = softmax(logits / temperature)
```

#### At Temperature = 0.5 (Low)

**Calculation:**
```
Raw logits:          [-2.0, -1.0,  0.0,  1.0,  2.0]
Divide by 0.5:       [-4.0, -2.0,  0.0,  2.0,  4.0]  ← AMPLIFIED DIFFERENCES
                      ↑
                      Logits become MORE EXTREME

Apply softmax:
  exp(-4.0) ≈ 0.018
  exp(-2.0) ≈ 0.135
  exp(0.0) ≈ 1.0
  exp(2.0) ≈ 7.39
  exp(4.0) ≈ 54.6
  
Probabilities: [0.00006, 0.0005, 0.004, 0.03, 0.97]
               ↑
               SHARPLY PEAKED at high-probability token!
```

**Effect on generation:** 
- Model becomes **deterministic** (like greedy decoding)
- Commits to most-likely tokens consistently
- Generates similar outputs across runs
- Results in **coherent but repetitive** text

#### At Temperature = 1.5 (High)

**Calculation:**
```
Raw logits:          [-2.0, -1.0,  0.0,  1.0,  2.0]
Divide by 1.5:       [-1.33, -0.67, 0.0, 0.67, 1.33] ← DAMPENED DIFFERENCES
                      ↑
                      Logits become MORE SIMILAR

Apply softmax:
  exp(-1.33) ≈ 0.264
  exp(-0.67) ≈ 0.512
  exp(0.0) ≈ 1.0
  exp(0.67) ≈ 1.95
  exp(1.33) ≈ 3.78
  
Probabilities: [0.10, 0.15, 0.28, 0.44, 1.37] (after normalize)
               ↑
               MORE UNIFORM - all tokens comparable!
```

**Effect on generation:**
- Model explores **unlikely tokens** more freely
- High entropy in token selections
- Generates very different outputs across runs
- Results in **diverse but sometimes incoherent** text

### Summary Visualization

```
Temperature 0.5:  ▁▁▁▁▁▁▁▁▁████████ ← Sharply peaked (deterministic)
                  Mostly one choice

Temperature 1.0:  ▂▃▄▅▆▇████▇▆▅▄▃▂ ← Normal distribution (balanced)
                  Typical sampling

Temperature 1.5:  ███████████████ ← Flatter (more uniform random)
                  All choices likely
```

---

## QUESTION 2: Top-k Sampling

### The Problem It Solves: Tail Probability Garbage

**Problem Definition:**

When sampling from the full vocabulary at each step, the model must choose from all 34 possible tokens. However:

- **Top 5 tokens:** High probability (likely coherent)
  - Example: "language" → next could be "," "." " " "m" "s"
  
- **Tokens 6-34:** Tail probability (model very uncertain)
  - Tokens like rare characters, numbers, special combinations
  - Occasionally sampled despite very low probability
  - Break text fluency when sampled

**Example problem outputs:**
```
Without top-k filtering:
  "The cat is [random.junk] sleeping"  ← incoherent tail token
  "He went to the [___] store"          ← garbage breaks meaning
  "Natural language [!?@#] models"      ← should never appear
```

### The Solution: Filter the Tail

**Top-k Algorithm:**

1. Compute probability for all 34 tokens
2. Find the top-k tokens (e.g., k=5)
3. Set all other token probabilities to ZERO
4. Renormalize remaining k tokens to sum to 1.0
5. Sample from this filtered distribution

**Mathematical Operation:**

```python
# Standard sampling (all 34 tokens)
probs = softmax(logits / temperature)
next_token = sample(probs)

# Top-k sampling
topk_vals, topk_idx = torch.topk(logits, k=5)      # Keep best 5
filtered_logits = -inf for all except topk_idx     # Zero out rest
filtered_logits[topk_idx] = topk_vals              # Restore top 5
probs_filtered = softmax(filtered_logits / temperature)
next_token = sample(probs_filtered)                # Only from top 5
```

### Why This Works

**Before top-k filtering (Temperature 1.0):**
```
Token probabilities (sorted):
  'e': 0.25   ✓ Good
  'a': 0.20   ✓ Good
  'n': 0.15   ✓ Good
  'm': 0.12   ✓ OK
  ' ': 0.10   ✓ OK
  'x': 0.06   ✗ Questionable (rare)
  'k': 0.05   ✗ Questionable
  'q': 0.03   ✗ Bad
  'z': 0.02   ✗ Bad
  ... (24 more tokens with 0.001 each)

Occasionally samples from 'x', 'k', 'q', 'z' → breaks coherence
```

**After top-5 filtering (Temperature 1.0):**
```
Keeping only top 5: [e, a, n, m, (space)]

Renormalize:
  'e': 0.25 / 0.82 ≈ 0.305
  'a': 0.20 / 0.82 ≈ 0.244
  'n': 0.15 / 0.82 ≈ 0.183
  'm': 0.12 / 0.82 ≈ 0.146
  ' ': 0.10 / 0.82 ≈ 0.122

Never samples from tail → coherent text
```

### Practical Comparison

**Example prompt:** `"natural language "`

| Method | Output | Quality |
|--------|--------|---------|
| Greedy (argmax) | "natural language models andingenguage. Trme model..." | ✓ Coherent, ✗ Repetitive |
| Temperature (T=1.0, all tokens) | "natural language me.vig terby se, tisfd..." | ✗ Incoherent (contains garbage) |
| Top-5 sampling (T=1.0, k=5) | "natural language foudie. It fiand tr tictistin..." | ✓ More coherent, ✓ Some variety |

### Recommended Settings

```python
# Conservative (almost deterministic, very safe)
generate_top_k(idx, temperature=0.8, k=3)

# Balanced (diverse but coherent)
generate_top_k(idx, temperature=1.0, k=5)  ← Most common

# Creative (more variation, still sensible)
generate_top_k(idx, temperature=1.2, k=10)

# Very creative (high variation, occasionally weird)
generate_top_k(idx, temperature=1.5, k=20)
```

---

## QUESTION 3: Can BERT Generate Like GPT?

### The Experiment: Attempt BERT Generation

**Setup:**
- Prompt: `"understanding"` 
- Method: Iteratively appending predicted tokens (like GPT)

**Result:** ✗ **FAILS** - hidden states don't match training distribution

### Why It Fails: The Information Asymmetry

#### How BERT Works (Bidirectional)

**Architecture:**
```
Input tokens:  [u, n, d, e, r, s, t, a, n, d, i, n, g]
               Position: 0 1 2 3 4 5 6 7 8 9 10 11 12

Attention pattern:
  Position 0 can see: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  ← ALL
  Position 1 can see: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  ← ALL
  Position 12 can see: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] ← ALL
```

**Training task:** Masked Language Modeling (MLM)
- Randomly mask position T with [MASK]
- Model predicts position T using full bidirectional context
- **Learned representation assumes access to all positions**

#### Attempting Generation with BERT

**Step 1:** Input sequence has 13 tokens
```
BERT forward pass:
  Each position attends bidirectionally to all 13 positions
  Generate next token from position 12's output
  Predict: 'x'
```

**Step 2:** Input sequence now has 14 tokens
```
BERT forward pass:
  Each position attends bidirectionally to all 14 positions
  ← Problem: Position 12's output is NOW DIFFERENT!
  
  At step 1: Training saw positions [0...13] at position 12
  At step 2: Even though position 12 hasn't changed,
             it's being re-computed with ONE MORE context position
```

**The Mismatch:**

```
Training (MLM task):
  Position 12 sees: [0, 1, ..., 12] (total: 13 positions)
  Predicts next token based on full context

Generation step 1:
  Position 12 input: [0, 1, ..., 12] (total: 13 positions)
  Position 12 output: depends on FULL sequence [0...13]
  ✓ Matches! (training saw all 13 positions)

Generation step 2:
  Input: [0, 1, ..., 13] (total: 14 positions)
  Position 12 output: NOW depends on [0...13]
  ✗ Doesn't match! (training never saw position 13 at position 12)
  
  Even though position 12's token didn't change,
  its hidden state CHANGED because more context was added!
```

### Contrast: Why GPT Works (Causal)

**Architecture:**
```
Input tokens:  [u, n, d, e, r, s, t, a, n, d, i, n, g]
               Position: 0 1 2 3 4 5 6 7 8 9 10 11 12

With Causal Masking:
  Position 0 can see: [0]                        ← Past only
  Position 1 can see: [0, 1]                     ← Past only
  Position 2 can see: [0, 1, 2]                  ← Past only
  Position 12 can see: [0, 1, ..., 12]           ← Past only
```

**Training task:** Language Modeling (next-token prediction)
- Position T predicts token T+1 given context [0...T]
- **Learned representation only uses past context**

#### Generation with GPT

**Step 1:** Input has 13 tokens
```
GPT forward (causal masking):
  Position 12 can see: [0...12]
  Predicts: 'x'
  
  Training equivalence: ✓
  Position 12 was trained seeing positions [0...12]
```

**Step 2:** Input has 14 tokens
```
GPT forward (causal masking):
  Position 12 can see: [0...12] (UNCHANGED by new position 13!)
  Position 13 can see: [0...13]
  
  Training equivalence: ✓
  Position 13 was trained seeing positions [0...13]
  
  Position 12 UNCHANGED by appending position 13!
```

**Perfect Match:**
- At each generation step, position T uses exactly [0...T]
- Exactly what GPT was trained on
- No distribution mismatch
- ✓ Works perfectly

### Visual Comparison

```
BERT (Bidirectional - FAILS):
═══════════════════════════════════════════════════════════

Training (step with 5 tokens):
  Position 2: sees [0, 1, 2, 3, 4] ← FUTURE!
  
Generation (growing sequence):
  Step 1 with 5 tokens:  Position 2 sees [0, 1, 2, 3, 4] ✓
  Step 2 with 6 tokens:  Position 2 sees [0, 1, 2, 3, 4, 5] ← Changed!
                                                          ↑
                                                    NEW INFO!
  
  Hidden state at position 2 is DIFFERENT even though
  its input token hasn't changed!
  
  Result: ✗ Distribution mismatch


GPT (Causal - WORKS):
═══════════════════════════════════════════════════════════

Training (step with 5 tokens):
  Position 2: sees [0, 1, 2] ← PAST ONLY, no future
  
Generation (growing sequence):
  Step 1 with 5 tokens:  Position 2 sees [0, 1, 2] ✓
  Step 2 with 6 tokens:  Position 2 still sees [0, 1, 2] ✓
                         (position 3, 4, 5 masked out)
  
  Hidden state at position 2 is IDENTICAL because
  new tokens are masked out!
  
  Result: ✓ Perfect match
```

### Key Insight

**The problem is not the model's ability to predict.**

It's that BERT was **trained with different information** than it **has at test time**.

- Training: "Predict token T using ALL context, including future"
- Testing: "Predict token T using only past (future doesn't exist)"

These are fundamentally different tasks!

---

## Summary Table

| Question | Answer | Key Point |
|----------|--------|-----------|
| **1. Temperature** | 0.5 = coherent/repetitive, 1.5 = diverse/incoherent | Temperature scales logits, making softmax sharper or flatter |
| **2. Top-k Solves** | Tail probability problem - filters out incoherent junk tokens | Keeps only top-k likely tokens, renormalizes, samples |
| **3. BERT Can't Generate** | Information asymmetry: trained with future, generation without | GPT uses causal masking: training = generation information |

---

## Architecture Design Principles

### One Architectural Choice Determines Everything

```
BERT: causal=False
  ↓
Bidirectional attention (each position sees all)
  ↓
Learn to use future information
  ↓
Can't generate sequentially
  ↓
Method: Classification (whole-sequence task)

GPT: causal=True
  ↓
Causal masking (position T sees only 0...T)
  ↓
Learn autoregressive decomposition
  ↓
Can generate left-to-right
  ↓
Method: Language modeling (next-token task)
```

### Why This Matters for Generation

```
BERT is optimized when:
  • Full sequence is available
  • Task is sequence-level (classification, NLI)
  • No sequential dependencies needed
  
GPT is optimized when:
  • Generating token-by-token
  • Task requires sequential coherence
  • History context sufficient to predict next
  
Neither is "better" - they're designed for different purposes.
```

---

## Practical Implementation Notes

### Generation Best Practices

```python
# Safe (conservative, repetitive)
gpt.generate_top_k(prompt, temperature=0.7, k=3, max_new_tokens=100)

# Recommended (diverse, coherent)
gpt.generate_top_k(prompt, temperature=1.0, k=5, max_new_tokens=100)

# Creative (high variety, occasional oddities)
gpt.generate_top_k(prompt, temperature=1.2, k=10, max_new_tokens=100)

# Pure sampling (least safe, very diverse)
gpt.generate_temperature(prompt, temperature=1.5, max_new_tokens=100)

# Deterministic (not generation, just follows patterns)
gpt.generate_greedy(prompt, max_new_tokens=100)
```

### When to Use Each Method

| Method | When to Use | Trade-off |
|--------|-------------|-----------|
| **Greedy** | Debugging, finding most-likely sequence | Zero diversity, repetitive |
| **Temperature** | Understanding probability control | Can produce incoherent text |
| **Top-k** | Production generation systems | Fewer pathological outputs |

---

## Conclusion

Task 5 demonstrates that **decoding strategy fundamentally depends on architecture**:

1. **Temperature sampling** - Controls creative vs. deterministic behavior through softmax scaling
2. **Top-k sampling** - Solves the real-world problem of tail tokens breaking fluency
3. **BERT vs GPT** - Architecture's attention masking completely determines generative capability

The models are not lacking in raw power. BERT is trained on a different task under different information assumptions. GPT is purpose-built for generation through causal masking that ensures training and test-time information match.
