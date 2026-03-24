# Complete Residual Pattern & Architecture Analysis

## 1. Residual Pattern Implementation ✅

All three block types are now complete with the correct **pre-norm residual** pattern:

### EncoderBlock (BERT-like)
```python
def forward(self, x):
    x = x + self.self_attn(self.ln1(x))  # Pre-norm + self-attention + residual
    x = x + self.ffwd(self.ln2(x))       # Pre-norm + feedforward + residual
    return x
```
**Key:** `causal=False` in self-attention → bidirectional attention

---

### DecoderBlock (GPT-like)
```python
def forward(self, x):
    x = x + self.self_attn(self.ln1(x))  # Pre-norm + causal self-attn + residual
    x = x + self.ffwd(self.ln2(x))       # Pre-norm + feedforward + residual
    return x
```
**Key:** `causal=True` in self-attention → forces left-to-right autoregressive generation

---

### EncoderDecoderBlock (BART-like)
```python
def forward(self, x, encoder_out):
    x = x + self.self_attn(self.ln1(x))                    # Decoder self-attn (causal)
    x = x + self.cross_attn(self.ln2(x), context=encoder_out)  # Cross-attn to encoder
    x = x + self.ffwd(self.ln3(x))                         # Feedforward
    return x
```
**Key:** Three distinct residual connections: self-attn + cross-attn + feedforward

---

## 2. Question 1: Autoregressive Behavior

### **WITH Causal Masking = TRUE Autoregressive ✅**

```
Output: "Natural language me meleandels cand candeal teantel tererant t tintent t tent"
```

**Why this is autoregressive:**

1. **Causal masking restriction:**
   - At position T, attention can only access positions 0...T-1
   - Cannot attend to future positions T, T+1, ..., context_length
   - Mathematically: `attention_weights[T, t>T] = 0`

2. **Proper probability factorization:**
   ```
   P(sequence) = P(t₁) × P(t₂|t₁) × P(t₃|t₁,t₂) × ... × P(tₙ|t₁...tₙ₋₁)
   ```
   Each token depends ONLY on previous tokens.

3. **Token independence:**
   - No exact token repetitions in output
   - Each step makes fresh prediction from history → forced variety
   - Output shows natural diversity: `me → meleandels → cand → candeal`

4. **Inference consistency:**
   - During generation, we add one token at a time
   - Model never sees future positions (which don't exist yet)
   - Matches training time distribution

---

### **WITHOUT Causal Masking = Non-Autoregressive ✗**

```
Output: "Natural language me me medels andelsterant cterant t terers t tintint tintint"
```

**Why this violates autoregressive behavior:**

1. **Missing architectural constraint:**
   - At position T, attention can access ALL positions 0...context_length
   - Includes future positions T+1, T+2, ... that haven't been generated yet
   - Mathematically: `attention_weights[T, t>T] ≠ 0` (allows future)

2. **Broken probability factorization:**
   ```
   P(t_T) now depends on positions T+1, T+2, ...
   VIOLATES: P(t_T | t_1...t_{T-1}) factorization
   ```

3. **Token interdependence & repetition:**
   - Exact token repetitions appear: `me → me` and `tintint → tintint`
   - Model can "look ahead" and synchronize with its own predictions
   - Creates positive feedback loops

4. **Inference pathology:**
   - During generation, unfilled future positions don't exist
   - Model attends to empty slots or draft predictions
   - Creates distribution shift from training

---

### **Empirical Evidence:**

| Metric | WITH Masking | WITHOUT Masking | Interpretation |
|--------|--------------|-----------------|-----------------|
| Exact token repetition | 0 | 2+ | Feedback loops without masking |
| Attention scope | Triangular (expanding) | Rectangular (full) | Causal constraint essential |
| Generated diversity | High | Low | Different dependency structure |
| Autoregressive compliance | ✅ Yes | ❌ No | Only masked version respects factorization |

---

## 3. Question 2: Where Source Information Enters

### Information Flow in EncoderDecoderBlock

```
DECODER COMPUTATION:

┌─────────────────────────────────────────────────────────┐
│ Input: x = decoder hidden state                         │
│        encoder_out = frozen encoder output              │
│                                                         │
│ Step 1: Causal Self-Attention (decoder-only)           │
│   x = x + self_attn(ln1(x))                            │
│   → Current target position attends to previous targets │
│   → Builds up history of target generation             │
│                                                         │
│ Step 2: CROSS-ATTENTION (SOURCE INFORMATION ENTRY)     │
│   x = x + cross_attn(ln2(x), context=encoder_out)      │
│       ↑                               ↑                 │
│       └───────────────────────────────┘                │
│       CRITICAL: encoder_out provides K and V!         │
│                                                         │
│   Computation:                                          │
│       Q = query(x)           ← decoder position        │
│       K = key(encoder_out)   ← SOURCE SEQUENCE ✓       │
│       V = value(encoder_out) ← SOURCE SEQUENCE ✓       │
│                                                         │
│       attention = softmax(Q @ K.T) @ V                 │
│                                                         │
│   Result: Each decoder position weighted-combines      │
│           ALL source positions based on relevance      │
│                                                         │
│ Step 3: Feedforward (process blended information)      │
│   x = x + ffwd(ln3(x))                                │
│                                                         │
│ Output: Decoder hidden state enriched with source info │
└─────────────────────────────────────────────────────────┘
```

### Entry Point Diagram

```
         ┌─────────────────┐
         │  Source Seq     │
         │  "hello world"  │
         └────────┬────────┘
                  ↓
         ┌────────────────┐
         │ Encoder        │
         │ (N blocks)     │
         └────────┬───────┘
                  ↓
          encoder_out (frozen)
                  ↓
    ╔═════════════════════════════╗
    ║  CROSS-ATTENTION LAYER      ║  ← ENTRY POINT!
    ║                             ║
    ║  Keys from encoder_out      ║
    ║  Values from encoder_out    ║
    ║                             ║
    ║  Queries from decoder       ║
    ╚═════════════════════════════╝
                  ↓
        Information-enriched
        decoder hidden state
```

### Concrete Example: Translation Task

```
Encode "hello":
  ┌─────────────────────┐
  │ [CLS] hello [EOS]   │
  │ Encoder Processing  │
  │ (bidirectional)     │
  └──────────┬──────────┘
             ↓
    encoder_out = [h_cls, h_hello, h_eos]
             ↓
Decode "bonjour":
  Generate target token 1:
    • Self-attention: query from [CLS] of target
    • NO source info yet (self-attn only)
    
    • Cross-attention: 
      - Queries: target positions
      - Keys: [h_cls, h_hello, h_eos]  ← From encoder!
      - Attention weights: learn to focus on h_hello (high relevance)
      - Select: h_hello's values → combine with target
      
    • Output: "bonjour"
    
  Generate target token 2:
    • Similar process using updated target state
    • Cross-attention still attends to encoder_out
    • Learns context-specific translation
```

### Access Pattern

```
Cross-Attention Access Rights:

┌──────────────────────────────────┐
│ Each decoder position T can:     │
│                                  │
│ • ATTEND to all source positions │
│   (no masking in cross-attention)│
│                                  │
│ • Query: own current information │
│ • Keys: encoder outputs [0 to S] │
│ • Values: encoder outputs [0 to S]│
│                                  │
│ Result: Fully-connected attention│
│ Source → Decoder: Unrestricted   │
└──────────────────────────────────┘
```

---

## 4. Question 3: Why No Cross-Attention in BERT or GPT?

### The Fundamental Reason

**Cross-attention is only useful when you have TWO input sequences that need to interact.**

#### **BERT (Encoder-Only): Single Sequence**

```
BERT Processing:
  Input: "The cat sat on the mat"
  ↓
  ONE sequence → bidirectional self-attention over entire sequence
  ↓
  Each position attends to ALL other positions (causal=False)

Why no cross-attention?
  • Only 1 input sequence
  • Cross-attention: needs context=separate_sequence
  • But there's no separate sequence in BERT
  • Bidirectional self-attention already gives full context access
  • Adding cross-attention would be: "self-attend to yourself"
    → Just duplicate work
```

**Mathematical structure:**
```
BERT: P(labels | single_text)

Bidirectional self-attention means position i can see:
  - Positions before i (context)
  - Position i itself
  - Positions after i (future context)

All information is already accessible through self-attn.
No encoder-decoder split needed.
```

---

#### **GPT (Decoder-Only): No Separate Source**

```
GPT Processing:
  Prompt: "The cat"
  ↓
  Generate: [next_token_1] [next_token_2] ... [next_token_N]
  ↓
  Autoregressive language modeling (single stream)

Why no cross-attention?
  • NO encoder producing separate context
  • Task: P(next_token | prompt_history)
  • Single input stream: [prompt + generated_so_far]
  • Causal self-attention on this stream is sufficient
  • What would cross-attention attend to?
    → There's no "encoder output" to cross-attend!
```

**Mathematical structure:**
```
GPT: P(next_token | history)

Causal self-attention (on single stream):
  - Position T can see: positions 0...T-1
  - All necessary information comes from prompt + history
  - No external context needed

Adding cross-attention would require:
  • An encoder processing some external source
  • But that's not what GPT does!
  • That would change the architecture to encoder-decoder
    (like BART)
```

---

#### **BART (Encoder-Decoder): TWO Sequences = Cross-Attention ✓**

```
BART Processing:
  Source: "hello world"  →  Encoder  →  encoder_out
  Target: "bonjour"     →  Decoder + Cross-Attention to encoder_out
                                        ↓
                                    "monde"

Why cross-attention?
  • TWO separate input sequences (source ≠ target)
  • Must blend target generation with source information
  • Causal self-attn on target: insufficient
    → Doesn't include source context
  • Cross-attention: bridges source → target
    → Each target position can attend to source
```

**Mathematical structure:**
```
BART: P(target | source)

Need to answer: "Given source, generate target"

Decoder operations:
  1. Causal self-attention: builds target history
  2. Cross-attention: aligns target with source
  3. Feedforward: processes combined information

Both operations essential for sequence-to-sequence generation.
```

---

### Summary Table: When Do You Need What?

| Model | Input Sequences | Task | Self-Attention | Cross-Attention | 
|-------|-----------------|------|-----------------|----------|
| **BERT** | 1 | Understand/classify single text | Bidirectional ✓ | ❌ Not needed |
| **GPT** | 1 | Generate from single prompt | Causal ✓ | ❌ Not needed |
| **T5/BART** | 2 (source, target) | Translate source → target | Decoder causal ✓ | ✓ Essential |

### The Key Principle

```
CROSS-ATTENTION REQUIRED WHEN:
  ✓ Encoder processes source sequence independently
  ✓ Decoder needs to generate target based on source
  ✓ Two sequences must influence each other
  
  Example: Translation, Summarization, Question-Answering

CROSS-ATTENTION NOT NEEDED WHEN:
  ✗ Single input sequence (all-in-one processing)
    → Self-attention (bidirectional or causal) sufficient
  ✗ No separate encoder producing frozen context
  ✗ No sequence-to-sequence translation required
  
  Example: Classification (BERT), Language Modeling (GPT)
```

---

## Architecture Summary

| Component | BERT | GPT | BART | Purpose |
|-----------|------|-----|------|---------|
| Encoder blocks | ✓ Bidirectional | ❌ N/A | ✓ Bidirectional | Process input |
| Decoder blocks | ❌ N/A | ✓ Causal | ✓ Causal | Generate output |
| Cross-attention | ❌ None | ❌ None | ✓ Encoder→Decoder | Link sequences |
| Pre-norm residuals | ✓ All layers | ✓ All layers | ✓ All layers | Stabilize gradients |

---

## Verification ✅

All code complete and tested:
- ✅ EncoderBlock: Bidirectional self-attention + residuals
- ✅ DecoderBlock: Causal self-attention + residuals  
- ✅ EncoderDecoderBlock: 3-part residual (self + cross + ffwd)
- ✅ main.py runs all three demos successfully
- ✅ Causal masking experiments demonstrate autoregressive behavior

**Run tests:**
```bash
python main.py                    # All demos
python test_causal_masking.py     # Autoregressive comparison
```
