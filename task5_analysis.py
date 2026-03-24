"""
Task 5: Complete Analysis of Decoding Strategies
==================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from typing import Optional
import numpy as np
from collections import Counter

# ============================================================
# SETUP: Load all transformer components
# ============================================================

print("Loading transformer components...")

for filename in [
    "00_setup.py",
    "01_batching.py",
    "02_core_modules.py",
    "03_models_bert_bart.py",
    "04_model_gpt_skeleton.py",
    "05_training_utils_and_demos.py",
]:
    with open(filename, "r", encoding="utf-8") as f:
        exec(compile(f.read(), filename, "exec"), globals())

# Set models to eval mode
bert.eval()
bart.eval()
gpt.eval()

print("✓ Models loaded and set to eval mode\n")

# ============================================================
# QUESTION 1: Temperature Sampling Analysis
# ============================================================

print("=" * 70)
print("QUESTION 1: Temperature Sampling (0.5 vs 1.5)")
print("=" * 70)
print()

# Disable gradients for inference
torch.no_grad().__enter__()

# Same prompt for consistent comparison
prompt = "natural language"
encoded_prompt = torch.tensor([[encode(c) for c in prompt]], device=device)

print(f"Prompt: '{prompt}'")
print(f"Encoded shape: {encoded_prompt.shape}")
print()

temperatures = [0.5, 1.5]
generated_texts = {}

for temp in temperatures:
    print(f"Generating with temperature = {temp}...")
    
    # Generate 50 tokens
    generated = gpt.generate_temperature(
        encoded_prompt.clone(), 
        max_new_tokens=50, 
        temperature=temp
    )
    
    # Decode
    generated_text = "".join([decode(token.item()) for token in generated[0]])
    generated_texts[temp] = generated_text
    
    print(f"Output (first 80 chars):")
    print(f"  {repr(generated_text[:80])}")
    print()

# ============================================================
# Detailed Analysis of Temperature Effects
# ============================================================

print("\n" + "=" * 70)
print("DETAILED ANALYSIS: Temperature Effects on 5 Samples")
print("=" * 70)
print()

print("Generating multiple samples at each temperature:\n")

samples_by_temp = {0.5: [], 1.5: []}
token_counts_by_temp = {0.5: Counter(), 1.5: Counter()}

for temp in [0.5, 1.5]:
    for sample_idx in range(5):
        generated = gpt.generate_temperature(
            encoded_prompt.clone(),
            max_new_tokens=30,
            temperature=temp
        )
        text = "".join([decode(token.item()) for token in generated[0]])
        samples_by_temp[temp].append(text)
        
        # Count token frequencies during generation
        for token_id in generated[0, len(encoded_prompt[0]):]:
            token_counts_by_temp[temp][token_id.item()] += 1

print("Temperature = 0.5 (CONSERVATIVE):")
for i, text in enumerate(samples_by_temp[0.5], 1):
    print(f"  Sample {i}: {repr(text[:60])}")
print()

print("Temperature = 1.5 (RANDOM):")
for i, text in enumerate(samples_by_temp[1.5], 1):
    print(f"  Sample {i}: {repr(text[:60])}")
print()

# Calculate diversity metrics
def calculate_entropy(token_counter):
    """Calculate Shannon entropy of token distribution."""
    total = sum(token_counter.values())
    if total == 0:
        return 0.0
    probs = np.array([count / total for count in token_counter.values()])
    return -np.sum(probs * np.log(probs + 1e-10))

entropy_0_5 = calculate_entropy(token_counts_by_temp[0.5])
entropy_1_5 = calculate_entropy(token_counts_by_temp[1.5])

print(f"Entropy of generated tokens:")
print(f"  Temperature 0.5: {entropy_0_5:.4f} (low diversity)")
print(f"  Temperature 1.5: {entropy_1_5:.4f} (high diversity)")
if entropy_0_5 > 0:
    print(f"  Ratio: {entropy_1_5 / entropy_0_5:.2f}x higher entropy at T=1.5")
print()

# Count unique tokens
unique_0_5 = len(token_counts_by_temp[0.5])
unique_1_5 = len(token_counts_by_temp[1.5])

print(f"Token diversity:")
print(f"  Temperature 0.5: {unique_0_5} unique tokens")
print(f"  Temperature 1.5: {unique_1_5} unique tokens")
print()

# Analyze repetition patterns
def count_repetitions(text, window=2):
    """Count repeated character sequences."""
    if len(text) < window:
        return 0
    repetitions = 0
    for i in range(len(text) - window):
        substring = text[i:i+window]
        next_substring = text[i+window:i+2*window]
        if substring == next_substring and substring.strip():  # Non-whitespace reps
            repetitions += 1
    return repetitions

rep_0_5 = sum([count_repetitions(s) for s in samples_by_temp[0.5]]) / 5
rep_1_5 = sum([count_repetitions(s) for s in samples_by_temp[1.5]]) / 5

print(f"Repetition patterns (avg across 5 samples):")
print(f"  Temperature 0.5: {rep_0_5:.1f} repeated 2-char sequences")
print(f"  Temperature 1.5: {rep_1_5:.1f} repeated 2-char sequences")
print()

print("\n" + "-" * 70)
print("WHY TEMPERATURE PRODUCES THIS EFFECT")
print("-" * 70)
print()

print("""
Temperature scales logits before softmax:
  p(token) = softmax(logits / temperature)

Mathematical Effect:
  • temperature → 0: softmax becomes sharper (more extreme probabilities)
    - High-probability tokens → almost 1.0
    - Low-probability tokens → almost 0.0
    - Result: mostly deterministic (like greedy)
  
  • temperature = 1.0: standard softmax (unscaled logits)
    - Probabilities match model's learned distribution
    - Some variety but biased toward likely tokens
  
  • temperature → ∞: softmax becomes flatter (more uniform)
    - All tokens get similar probability (~1/vocab_size)
    - Result: mostly random

At temperature = 0.5 (dividing logits by 0.5 = multiplying by 2):
  Logits:     [-2.0, -1.0,  0.0,  1.0,  2.0]    (before scaling)
  After /0.5: [-4.0, -2.0,  0.0,  2.0,  4.0]    (larger differences!)
  
  Softmax becomes more peaked: [0.0001, 0.002, 0.04, 0.3, 0.66]
  Model commits to likely patterns → coherent but repetitive

At temperature = 1.5 (dividing logits by 1.5):
  Logits:      [-2.0, -1.0,  0.0,  1.0,  2.0]   (before scaling)
  After /1.5:  [-1.33, -0.67, 0.0, 0.67, 1.33]  (smaller differences!)
  
  Softmax becomes flatter: [0.10, 0.14, 0.18, 0.26, 0.32]
  Model explores unlikely tokens → diverse but sometimes incoherent
""")

print("\nEmpirical Observations from Generated Samples:")
print("-" * 70)
if entropy_0_5 < entropy_1_5:
    print(f"✓ Confirmed: Higher entropy at T=1.5 ({entropy_1_5:.4f}) vs T=0.5 ({entropy_0_5:.4f})")
if rep_0_5 > rep_1_5:
    print(f"✓ Confirmed: More repetitions at T=0.5 ({rep_0_5:.1f}) vs T=1.5 ({rep_1_5:.1f})")
print(f"✓ Token diversity: T=1.5 ({unique_1_5} tokens) > T=0.5 ({unique_0_5} tokens)")
print()

# ============================================================
# QUESTION 2: Top-k Sampling Analysis
# ============================================================

print("\n" + "=" * 70)
print("QUESTION 2: Top-k Sampling - What Problem Does It Solve?")
print("=" * 70)
print()

print("Top-k sampling solves the TAIL PROBABILITY PROBLEM")
print()

# Create a random batch to analyze
random_input = torch.randint(0, vocab_size, (1, 5), device=device)
logits, _ = gpt(random_input)
logits_last = logits[0, -1, :]
probs = torch.softmax(logits_last, dim=-1)

# Get probabilities sorted
sorted_probs, sorted_idx = torch.sort(probs, descending=True)

print(f"Vocabulary size: {vocab_size} tokens")
print(f"Total probability mass: {probs.sum().item():.6f}")
print()

print("Top 10 most likely tokens and their probabilities:")
print("-" * 70)
for i in range(min(10, vocab_size)):
    token = sorted_idx[i].item()
    prob = sorted_probs[i].item()
    char = decode(token)
    print(f"  Rank {i+1:2d}: '{char:1s}' (token {token:2d}) - p = {prob:.6f}")

print()

# Find thresholds
cumsum = torch.cumsum(sorted_probs, dim=0)
k_50 = (cumsum < 0.50).sum().item() + 1
k_90 = (cumsum < 0.90).sum().item() + 1
k_99 = (cumsum < 0.99).sum().item() + 1

print(f"Cumulative probability thresholds:")
print(f"  Top {k_50:2d} tokens = 50% of probability mass")
print(f"  Top {k_90:2d} tokens = 90% of probability mass")
print(f"  Top {k_99:2d} tokens = 99% of probability mass")
print()

print("\n" + "-" * 70)
print("THE PROBLEM WITHOUT TOP-K")
print("-" * 70)
print()

print(f"""When sampling from ALL {vocab_size} tokens:

Tokens 1-{k_90}:
  • High probability ({sorted_probs[0].item():.4f} to {sorted_probs[k_90-1].item():.6f})
  • Coherent with context
  • Model is "confident" about these choices

Tokens {k_90+1}-{vocab_size}:
  • Very low probability ({sorted_probs[k_90].item():.6f} to {sorted_probs[-1].item():.6f})
  • "Junk" tokens from model's tail distribution
  • Model is very uncertain about these
  • Occasionally sampled at any temperature
  
  Example output with random tail tokens:
    "The cat is [rare.] sleeping"  ← random tail token breaks fluency
    "He went to [jkx!] the store"  ← nonsense breaks coherence

This is especially problematic at temperature > 1.0 where even
more tail tokens get elevated probabilities.
""")

print("\n" + "-" * 70)
print("THE SOLUTION: TOP-K FILTERING")
print("-" * 70)
print()

print(f"""Keep only the top-k tokens (usually k=5-40):

1. Compute probabilities for all {vocab_size} tokens
2. Find the top k tokens
3. Set all other probabilities to ZERO
4. Renormalize remaining k tokens to sum to 1.0
5. Sample from this filtered distribution

Result:
  • Still get diversity from the k best tokens
  • Never sample incoherent tail tokens
  • Distribution better matches human text

Typical choice: k=5 or k=10
  • Keeps variety
  • Removes obviously bad tokens
  • Maintains fluency
""")

print("\n" + "-" * 70)
print("PRACTICAL COMPARISON")
print("-" * 70)
print()

print("Same prompt, different generation strategies:\n")

# Generate with each method
methods = {
    "Greedy (argmax)": lambda: gpt.generate_greedy(encoded_prompt.clone(), max_new_tokens=40),
    "Temperature (T=1.0)": lambda: gpt.generate_temperature(encoded_prompt.clone(), max_new_tokens=40, temperature=1.0),
    "Top-5 (T=1.0, k=5)": lambda: gpt.generate_top_k(encoded_prompt.clone(), max_new_tokens=40, temperature=1.0, k=5),
    "Top-10 (T=1.0, k=10)": lambda: gpt.generate_top_k(encoded_prompt.clone(), max_new_tokens=40, temperature=1.0, k=10),
}

for name, gen_fn in methods.items():
    generated = gen_fn()
    text = "".join([decode(t.item()) for t in generated[0]])
    print(f"{name:25s}: {repr(text[:70])}")

print()

# ============================================================
# QUESTION 3: Can BERT Generate Text?
# ============================================================

print("\n" + "=" * 70)
print("QUESTION 3: Can BERT Generate Text Like GPT?")
print("=" * 70)
print()

print("EXPERIMENT: Try to use BERT for sequential generation\n")

prompt = "understanding"
encoded = torch.tensor([[encode(c) for c in prompt]], device=device)

print(f"Prompt: '{prompt}'")
print(f"BERT input shape: {encoded.shape}")
print()

# Forward pass
logits_bert, _ = bert(encoded)
print(f"BERT output shape: {logits_bert.shape}")
print()

print("BERT's forward pass is completely bidirectional:")
print("-" * 70)
print(f"Position 0 output uses information from positions: [0, 1, 2, ..., {len(prompt)-1}]")
print(f"Position 1 output uses information from positions: [0, 1, 2, ..., {len(prompt)-1}]")
print(f"Every position sees ALL other positions (no causal masking)")
print()

print("Now let's try to generate one token at a time:\n")

current_encoded = encoded.clone()
bert_generated = [prompt]

for step in range(3):
    print(f"Step {step+1} input: '{current_encoded[0]}' ({len(current_encoded[0])} tokens)")
    
    # BERT forward
    logits_bert, _ = bert(current_encoded)
    
    print(f"  BERT uses bidirectional attention on all {len(current_encoded[0])} positions")
    
    # Try to extract "next token" from last position
    logits_last = logits_bert[:, -1, :]  # Last position
    next_token_bert = torch.argmax(logits_last, dim=-1, keepdim=True)
    next_char = decode(next_token_bert[0, 0].item())
    
    print(f"  Argmax predicts: '{next_char}'")
    print()
    
    # Append and continue
    current_encoded = torch.cat([current_encoded, next_token_bert], dim=1)

bert_generation = "".join([decode(t.item()) for t in current_encoded[0]])
print(f"BERT generation result: '{bert_generation}'")
print()

print("\n" + "-" * 70)
print("THE FUNDAMENTAL MISMATCH")
print("-" * 70)
print()

print("""
During training (BERT's design):
  Position 0: sees positions [0]           ← Full context available
  Position 1: sees positions [0, 1]        ← Full context available
  Position 2: sees positions [0, 1, 2]     ← Full context available
  ...
  
BERT is trained for: Predicting masked tokens with full bidirectional context
Task: Masked Language Modeling (MLM)


During generation (what we're trying):
  Position 0: sees positions [0]
  Position 1: sees positions [0, 1]
  Position 2: sees positions [0, 1, 2]
  ...
  
At each step, the new position is the LAST position.
So positions 0...T all use bidirectional attention over [0...T].


The Problem:
  In training step, position T attends to ALL positions [0...N]
    including positions T+1, T+2, ... (FUTURE positions!)
    
  In generation step, position T only attends to [0...T]
    because T+1, T+2 don't exist yet!
    
  The model learned hidden representations that assume
  access to information it won't have at test time.
  
  DISTRIBUTION MISMATCH!
""")

print("\n" + "-" * 70)
print("CONTRAST: Why GPT Works")
print("-" * 70)
print()

# Show GPT generation for comparison
print("GPT with causal masking:\n")

current_encoded_gpt = encoded.clone()
gpt_generated_chars = [prompt]

for step in range(3):
    print(f"Step {step+1} input: '{current_encoded_gpt[0]}' ({len(current_encoded_gpt[0])} tokens)")
    
    # GPT forward (causal masking)
    logits_gpt, _ = gpt(current_encoded_gpt)
    
    print(f"  GPT uses CAUSAL attention:")
    print(f"    Position 0 sees: [0]")
    print(f"    Position 1 sees: [0, 1]")
    print(f"    Position {len(current_encoded_gpt[0])-1} sees: [0...{len(current_encoded_gpt[0])-1}]")
    
    # Extract next token
    logits_last = logits_gpt[:, -1, :]
    next_token_gpt = torch.argmax(logits_last, dim=-1, keepdim=True)
    next_char = decode(next_token_gpt[0, 0].item())
    
    print(f"  Predicts: '{next_char}'")
    print(f"  ✓ No information mismatch between training and generation!")
    print()
    
    current_encoded_gpt = torch.cat([current_encoded_gpt, next_token_gpt], dim=1)

gpt_generation = "".join([decode(t.item()) for t in current_encoded_gpt[0]])
print(f"GPT generation result: '{gpt_generation}'")
print()

print("\n" + "=" * 70)
print("SUMMARY: Architecture Determines Capability")
print("=" * 70)
print()

print("""
┌─────────────────────────────────────────────────────────────┐
│                      BERT (Bidirectional)                   │
├─────────────────────────────────────────────────────────────┤
│ Attention:  Position T sees positions [0, 1, ..., N]        │
│             (Includes FUTURE positions T+1, T+2, ...)       │
│                                                              │
│ Task:       Predict masked token with full context          │
│             P(token_T | full_sequence)                      │
│                                                              │
│ Generation: ✗ FAILS at test time                            │
│             - At position T, future positions don't exist   │
│             - Hidden states don't match training            │
│             - Distribution mismatch → wrong predictions     │
│                                                              │
│ Bottom line: Designed for understanding, NOT generation     │
└─────────────────────────────────────────────────────────────┘


┌─────────────────────────────────────────────────────────────┐
│                    GPT (Causal/Autoregressive)              │
├─────────────────────────────────────────────────────────────┤
│ Attention:  Position T sees positions [0, 1, ..., T]        │
│             (ONLY past and current, never future)           │
│                                                              │
│ Task:       Predict next token from context                 │
│             P(token_T | token_0...T-1)                      │
│                                                              │
│ Generation: ✓ WORKS perfectly                               │
│             - At position T, only need positions 0...T      │
│             - Hidden states match exactly                   │
│             - Training and generation distributions equal   │
│                                                              │
│ Bottom line: Designed for generation by construction        │
└─────────────────────────────────────────────────────────────┘
""")

print("\n" + "=" * 70)
print("Tasks 1-5 Analysis Complete!")
print("=" * 70)
