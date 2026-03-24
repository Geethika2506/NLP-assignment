# CAUSAL MASKING COMPARISON REPORT
## Transformer Activity Analysis

**Experiment:** Compare GPT generation with causal masking ENABLED vs. DISABLED  
**Same Model Weights:** ✓ (copied state_dict)  
**Same Prompt:** `"Natural language "`  
**Same Decoding:** Greedy (argmax)  

---

## GENERATED OUTPUTS

### Output WITH Causal Masking (Normal GPT):
```
Natural language me meleandels cand candeal teantel tererant t tintent t tent
```

### Output WITHOUT Causal Masking (Bidirectional):
```
Natural language me me medels andelsterant cterant t terers t tintint tintint
```

---

## TWO CONCRETE DIFFERENCES

### 1️⃣ **REPETITION BEHAVIOR: Exact Token Repetition**

**Key Difference:**
- **WITH masking:** No immediate exact token repetitions (`me meleandels cand candeal`)
- **WITHOUT masking:** Exact token repetition appears (`me me medels` and later `tintint tintint`)

**Why this happens:**

When you enable bidirectional attention (no masking):
- Token at position T can attend to positions T, T+1, T+2, ... (future tokens)
- But during inference, these "future" positions are filled with previously generated tokens
- This creates a **feedback loop**: the model attends to its own previous outputs
- Result: stronger tendency to repeat the same token consecutively

When causal masking is enabled:
- Token at position T can ONLY attend to T, T-1, T-2, ... (past tokens)
- Forces the model to look only at history, making different choices from context
- Result: more varied token transitions

**Concrete evidence from outputs:**
```
WITHOUT masking: "me me medels"         ← Two consecutive "me" tokens
WITH masking:   "me meleandels cand"    ← Diverse transitions after initial "me"

WITHOUT masking: "tintint tintint"      ← Clear repetition of token pairs  
WITH masking:   "tintent t tent"        ← Varied token sequence
```

---

### 2️⃣ **PATTERN EMERGENCE: Local vs. Global Coherence**

**Key Difference:**
- **WITH masking:** Outputs show LOCAL patterns influenced by recent context
  - `"candeal teantel tererant"` - transitions follow left-to-right causality
  - Patterns emerge only from what was previously generated
  
- **WITHOUT masking:** Outputs influenced by future context (look-ahead effect)
  - `"andelsterant cterant"` - different pattern that could emerge from future-aware attention
  - Model can optimize differently knowing "future" position distributions

**Why this matters:**

```
Decoding step example (position T=10):

WITH CAUSAL MASKING:
  Attention pattern: ← only positions 0,1,2,...,9 (generated so far)
  Next token predicted from: {all previous 10 tokens}
  Result: Sequential dependency chain

WITHOUT CAUSAL MASKING:
  Attention pattern: ← positions 0,1,2,...,T,...,32 (including blanks/next predictions)
  Next token predicted from: {previous 10 + "future" positions with initial draft}
  Result: Can align with future predicted tokens (positive feedback)
```

**Concrete evidence in sequences:**

With masking:
```
Natural language | me | meleandels | cand | candeal | teantel | tererant
           ↓       ↓        ↓          ↓        ↓         ↓         ↓
        (start) (new)  (transition)  (new)   (shift)   (shift)   (new)
```

Without masking:
```
Natural language | me | me | medels | andelsterant | cterant | t
           ↓       ↓    ↓      ↓            ↓            ↓        ↓
        (start) (new) (REPEAT) (shift)  (lookahead)  (lookahead) (...)
```

---

## SUMMARY TABLE

| Aspect | WITH Causal Masking | WITHOUT Causal Masking |
|--------|-------------------|----------------------|
| **Exact token repetition** | Rare (`me meleandels`) | Common (`me me`, `tintint tintint`) |
| **Attention scope** | Positions 0...T only | Positions 0...32 (full width) |
| **Decoding behavior** | Forced left-to-right sequential | Can "look ahead" at future slots |
| **Token variety** | More diverse transitions | Stronger feedback loops, more repetition |
| **Information flow** | One-way: past → present | Bidirectional: past ↔ present ↔ future |

---

## 💡 KEY INSIGHTS

1. **Causal masking creates forced uniqueness:** By restricting attention to only past tokens, GPT is forced to make more varied predictions at each step. Without masking, the model can "echo" tokens by attending to patterns in nearby unfilled positions.

2. **Inference vs. Training mismatch:** Real GPT models train WITH causal masking and infer WITH causal masking (consistent). In this experiment, removing masking during inference on a masked-trained model creates a distribution shift, leading to unexpected repetitive generation.

3. **Architectural constraint shapes learned patterns:** The causal mask isn't just a constraint—it fundamentally shapes WHAT the model learns. Models trained with bidirectional attention would learn completely different features and wouldn't suffer the same repetition patterns when inferred without masking.

---

**Conclusion:** Causal masking is essential for autoregressive generation. It prevents the model from "cheating" by looking ahead and ensures a clean, sequential generation process. Disabling it causes the model to generate differently, with more exact-token repetitions, demonstrating how architectural constraints profoundly influence model behavior.
