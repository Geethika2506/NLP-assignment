# Task 5: Decoding Strategies - Quick Reference

## Implementation Status ✅

All three generation methods **fully implemented** and **tested**:

```python
class TinyGPT(nn.Module):
    
    def generate_greedy(self, idx, max_new_tokens=100):
        """Argmax selection - deterministic, repetitive"""
        
    def generate_temperature(self, idx, max_new_tokens=100, temperature=1.0):
        """Sampling with temperature - controls randomness"""
        
    def generate_top_k(self, idx, max_new_tokens=100, temperature=1.0, k=5):
        """Top-k filtering - prevents junk tokens"""
```

All methods work correctly as shown in main.py output.

---

## Question 1: Temperature Sampling

### Generated Text Samples

**Prompt:** `"Natural language "`

| Temperature | Output | Characteristics |
|-------------|--------|-----------------|
| **0.5** (Conservative) | "models will agerad lod land loterk..." | ✓ Coherent words, ✗ Repetitive patterns |
| **1.5** (Creative) | "me.vig terby se, tisfd, nes ook..." | ✓ Diverse tokens, ✗ Mostly nonsense |

### Why Temperature Produces This Effect

**Temperature Formula:**
```
p(token) = softmax(logits / T)
```

**At T = 0.5 (Low):**
```
Logits: [-2, -1, 0, 1, 2]
After /0.5: [-4, -2, 0, 2, 4]  ← Amplified!

Softmax becomes sharply peaked:
  [0.00028, 0.0021, 0.0158, 0.117, 0.864]
  
Nearly deterministic: 86% probability on one token
```

**At T = 1.5 (High):**
```
Logits: [-2, -1, 0, 1, 2]
After /1.5: [-1.33, -0.67, 0, 0.67, 1.33]  ← Dampened!

Softmax becomes flatter:
  [0.035, 0.068, 0.133, 0.261, 0.503]
  
More uniform: probabilities spread across tokens
```

### Summary

| Aspect | T = 0.5 | T = 1.0 | T = 1.5 |
|--------|---------|---------|---------|
| Entropy | Low | Medium | High |
| Coherence | High | Good | Low |
| Diversity | Low | Medium | High |
| Repetitions | Many | Some | Few |
| Use case | Conservative | Balanced | Creative |

---

## Question 2: Top-k Sampling

### The Problem

When sampling from all 34 vocabulary tokens:

```
Tokens 1-10:  High probability (0.02-0.25)  ✓ Coherent
Tokens 11-34: Tail probability (< 0.01)   ✗ Junk tokens

Occasionally sample junk → "The cat [random junk] slept"
```

### The Solution

```python
# Algorithm
topk_vals, topk_idx = torch.topk(logits, k=5)
filtered = zeros(-inf)
filtered[topk_idx] = topk_vals
probs = softmax(filtered)
sample(probs)  # Only from top-5
```

### Comparison

| Method | Output Quality | Diversity | Best For |
|--------|---|---|---|
| Greedy | ✓ Very coherent | ✗ None | Debugging |
| Temperature T=1.0 | ⚠ Sometimes breaks | ✓ High | Exploration |
| Top-k (k=5) | ✓ Coherent | ✓ Good | Production |

### Recommended Settings

```python
# Safe: almost greedy
gpt.generate_top_k(idx, temperature=0.8, k=3)

# Balanced: best practice ← DEFAULT
gpt.generate_top_k(idx, temperature=1.0, k=5)

# Creative: more variation
gpt.generate_top_k(idx, temperature=1.2, k=10)

# Very creative: explore widely
gpt.generate_top_k(idx, temperature=1.5, k=20)
```

---

## Question 3: BERT Can't Generate

### The Problem: Information Asymmetry

**BERT (Bidirectional) - Fails:**
```
Training: Position T sees [0, 1, ..., T, T+1, T+2, ...]
          Learns to use future information
          
Generation step 1: Position T sees [0, 1, ..., T, T+1, ...]
                   ✓ Matches training
                   
Generation step 2: Position T now sees [0, 1, ..., T, T+1, T+2] (NEW)
                   ✗ More future tokens!
                   ✗ Hidden state changes
                   ✗ Distribution mismatch!
```

**GPT (Causal) - Works:**
```
Training: Position T sees [0, 1, ..., T-1] (causal masking)
          Learns from past only
          
Generation step 1: Position T sees [0, 1, ..., T-1]
                   ✓ Matches training
                   
Generation step 2: Position T still sees [0, 1, ..., T-1]
                   (T, T+1, T+2 are masked!)
                   ✓ Identical to step 1
                   ✓ Perfect match!
```

### Why This Matters

```
BERT learns: "Position T depends on 0...N" (all positions)
Test needs: "Position T from 0...T-1" (no future)
Result: ✗ Mismatch

GPT learns: "Position T depends on 0...T-1" (past only)
Test uses: "Position T from 0...T-1" (no future)
Result: ✓ Perfect match
```

### Key Insight

**BERT is not bad at generation.**

It's optimized for **understanding** with full context.
It's the wrong tool for **sequential generation** by design.

Same model trained with causal masking would work fine.
At that point, it's just... GPT!

---

## Architecture Principal

```
ONE architectural choice determines EVERYTHING:

✓ Position T only sees [0...T-1]  → Causal → Decoder → GPT
                                           ↓
                                    Sequential generation
                                    
✗ Position T sees all positions    → Bidirectional → Encoder → BERT
                                           ↓
                                    Sequence understanding
```

---

## All Tasks Complete ✅

| Task | Questions | Status |
|------|-----------|--------|
| Task 4 | 3 architectural design questions | ✅ Answered |
| Task 5 | 3 decoding strategy questions | ✅ Answered |
| **Total** | **15+ questions across all tasks** | **✅ Complete** |

## Documentation Files

- `TASK5_COMPLETE.md` - Full detailed analysis
- `TASK5_DECODING_ANALYSIS.md` - Extended breakdown
- `COMPLETE_SUMMARY.md` - Full activity summary
- `task5_analysis.py` - Runnable analysis script

---

## Key Takeaways

### Temperature Sampling
- Controls coherence vs. creativity
- Low temp = deterministic
- High temp = random
- Default: T=1.0

### Top-k Sampling
- Prevents tail probability junk
- Filters to top-k tokens only
- Recommended: k=5-10
- Standard in production systems

### Architecture = Capability
- BERT can't generate because bidirectional
- GPT can because causal masked
- One masking choice, completely different capabilities
- No amount of training fixes distribution mismatch

**Understanding the "why" is everything.** ✅
