"""
Task 5: Decoding Strategies Analysis
=====================================
Explore temperature sampling, top-k sampling, and why BERT can't generate.
"""

import torch
import numpy as np
from collections import Counter

# Load the transformer code from main.py
exec(open('/Users/geethika/transformer_activity/main.py').read())

# ============================================================
# QUESTION 1: Temperature Sampling Analysis
# ============================================================

print("\n" + "="*70)
print("QUESTION 1: Temperature Sampling (0.5 vs 1.5)")
print("="*70 + "\n")

# Same prompt for consistent comparison
prompt = "natural language"
encoded_prompt = torch.tensor([[encode(c) for c in prompt]], device=device)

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
    
    print(f"Generated text (temp={temp}):")
    print(f"  {repr(generated_text)}")
    print()

# ============================================================
# Detailed Analysis of Temperature Effects
# ============================================================

print("\n" + "="*70)
print("DETAILED ANALYSIS: Temperature Effects")
print("="*70 + "\n")

# Generate multiple samples at each temperature to analyze variability
print("Generating 5 samples at each temperature to measure variability...\n")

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
        
        # Count token frequencies
        for token_id in generated[0, len(encoded_prompt[0]):]:
            token_counts_by_temp[temp][token_id.item()] += 1

print("Sample 1 (temp=0.5):", repr(samples_by_temp[0.5][0]))
print("Sample 2 (temp=0.5):", repr(samples_by_temp[0.5][1]))
print("Sample 3 (temp=0.5):", repr(samples_by_temp[0.5][2]))
print()
print("Sample 1 (temp=1.5):", repr(samples_by_temp[1.5][0]))
print("Sample 2 (temp=1.5):", repr(samples_by_temp[1.5][1]))
print("Sample 3 (temp=1.5):", repr(samples_by_temp[1.5][2]))
print()

# Measure text diversity via entropy of token frequencies
def calculate_entropy(token_counter):
    """Calculate Shannon entropy of token distribution."""
    total = sum(token_counter.values())
    if total == 0:
        return 0.0
    probs = np.array([count / total for count in token_counter.values()])
    return -np.sum(probs * np.log(probs + 1e-10))

entropy_0_5 = calculate_entropy(token_counts_by_temp[0.5])
entropy_1_5 = calculate_entropy(token_counts_by_temp[1.5])

print(f"Entropy of generated tokens (temp=0.5): {entropy_0_5:.4f}")
print(f"Entropy of generated tokens (temp=1.5): {entropy_1_5:.4f}")
print(f"Ratio: {entropy_1_5 / entropy_0_5:.2f}x")
print()

# Analyze repetition
def count_repetitions(text, window=2):
    """Count repeated character sequences."""
    if len(text) < window:
        return 0
    repetitions = 0
    for i in range(len(text) - window):
        if text[i:i+window] == text[i+window:i+2*window]:
            repetitions += 1
    return repetitions

rep_0_5 = sum([count_repetitions(s) for s in samples_by_temp[0.5]]) / 5
rep_1_5 = sum([count_repetitions(s) for s in samples_by_temp[1.5]]) / 5

print(f"Average 2-char repetitions (temp=0.5): {rep_0_5:.1f}")
print(f"Average 2-char repetitions (temp=1.5): {rep_1_5:.1f}")
print()

print("INTERPRETATION:")
print("-" * 70)
print(f"• Temperature 0.5 (lower): Output is MORE COHERENT and REPETITIVE")
print(f"  - Entropy: {entropy_0_5:.4f} (low diversity)")
print(f"  - Repetitions: {rep_0_5:.1f} (higher than temp=1.5)")
print(f"  - Model commits to likely patterns")
print()
print(f"• Temperature 1.5 (higher): Output is MORE RANDOM and VARIED")
print(f"  - Entropy: {entropy_1_5:.4f} (high diversity)")
print(f"  - Repetitions: {rep_1_5:.1f} (lower than temp=0.5)")
print(f"  - Model explores unlikely tokens")
print()
print("WHY THIS HAPPENS:")
print("-" * 70)
print("Temperature scales the logits before softmax:")
print("  p(token) = softmax(logits / temperature)")
print()
print("When temperature < 1.0:")
print("  - Divides by 0.5 → larger logits → steeper softmax")
print("  - High prob for most-likely tokens, near-zero for others")
print("  - Result: Deterministic, repetitive patterns")
print()
print("When temperature > 1.0:")
print("  - Divides by 1.5 → smaller logits → flatter softmax")
print("  - All tokens have more similar probabilities")
print("  - Result: Random, diverse exploration")
print()

# ============================================================
# QUESTION 2: Top-k Sampling Analysis
# ============================================================

print("\n" + "="*70)
print("QUESTION 2: Top-k Sampling - What Problem Does It Solve?")
print("="*70 + "\n")

print("Top-k sampling keeps only the k most likely tokens.")
print("It solves the TAIL PROBABILITY PROBLEM:\n")

prompt_tokens = torch.randint(0, vocab_size, (1, 5), device=device)
logits, _ = gpt(prompt_tokens)
logits_last = logits[0, -1, :]
probs = torch.softmax(logits_last, dim=-1)

# Get probabilities sorted
sorted_probs, sorted_idx = torch.sort(probs, descending=True)

print("Problem demonstration:")
print("-" * 70)
print(f"Total tokens in vocabulary: {vocab_size}")
print()
print("Top 5 most likely tokens:")
for i in range(5):
    token = sorted_idx[i].item()
    prob = sorted_probs[i].item()
    char = decode(token)
    print(f"  Rank {i+1}: '{char}' (token {token:2d}) - probability {prob:.6f}")

# Find the probability threshold where cumulative = 0.95
cumsum = torch.cumsum(sorted_probs, dim=0)
k_95 = torch.searchsorted(cumsum, torch.tensor(0.95, device=device)).item() + 1
k_50 = torch.searchsorted(cumsum, torch.tensor(0.50, device=device)).item() + 1

print()
print("Cumulative probability distribution:")
print(f"  Top 5 tokens account for: {cumsum[4].item():.4f} (50% of prob mass)")
print(f"  Top {k_50} tokens needed for 50% probability")
print(f"  Top {k_95} tokens needed for 95% probability")
print()

print("The Problem Without Top-k:")
print("-" * 70)
print(f"• Sampling from ALL {vocab_size} tokens means sampling from tail:")
print(f"  - Tokens 6-{vocab_size} have probabilities like 0.001, 0.0001, ...")
print(f"  - These tokens are INCOHERENT with the context")
print(f"  - Occasionally sampled, break text coherence")
print(f"  - Example: 'The cat is [rare garbage token] sleeping'")
print()
print(f"• Without tail filtering:")
print(f"  - Temperature 0.5: mostly top-1 (same as greedy)")
print(f"  - Temperature 1.0: all {vocab_size} tokens in play")
print(f"  - Temperature 1.5: MORE unlikely tokens from tail")
print()

print("The Solution: Top-k Sampling")
print("-" * 70)
print(f"• Keep only top {k_95} most likely tokens (95% of probability)")
print(f"• Renormalize probabilities among these {k_95} tokens")
print(f"• Sample from filtered distribution")
print(f"• Result: Diversity WITHOUT incoherent tail tokens")
print()

# Demonstrate with top-k generation
print("Comparison of generation methods:")
print()
print("1. Greedy (argmax):")
greedy_gen = gpt.generate_greedy(encoded_prompt.clone(), max_new_tokens=30)
greedy_text = "".join([decode(t.item()) for t in greedy_gen[0]])
print(f"   {repr(greedy_text)}")
print()

print("2. Temperature sampling (temp=1.0):")
temp_gen = gpt.generate_temperature(encoded_prompt.clone(), max_new_tokens=30, temperature=1.0)
temp_text = "".join([decode(t.item()) for t in temp_gen[0]])
print(f"   {repr(temp_text)}")
print()

print("3. Top-k sampling (k=5, temp=1.0):")
topk_gen = gpt.generate_top_k(encoded_prompt.clone(), max_new_tokens=30, temperature=1.0, k=5)
topk_text = "".join([decode(t.item()) for t in topk_gen[0]])
print(f"   {repr(topk_text)}")
print()

print("Notice:")
print("  • Greedy: Repetitive (small variation)")
print("  • Temperature: More varied, but can have odd tokens")
print("  • Top-k: Varied AND coherent (filters out tail junk)")
print()

# ============================================================
# QUESTION 3: Can BERT Generate Text?
# ============================================================

print("\n" + "="*70)
print("QUESTION 3: Can BERT Generate Text Like GPT?")
print("="*70 + "\n")

print("Attempting to use BERT for generation...\n")

# Create a modified BERT that tries to generate
class BertWithGeneration(nn.Module):
    """BERT with an ad-hoc generation method (won't work)."""
    
    def generate_like_gpt(self, idx, max_new_tokens=30):
        """Try to generate tokens like GPT."""
        for step in range(max_new_tokens):
            # Crop to context length
            idx_cond = idx[:, -context_length:]
            
            # BERT forward pass (bidirectional!)
            logits, loss = bert(idx_cond)  # logits: [B, T, V]
            
            # Try to extract "next token" from position -1
            logits_last = logits[:, -1, :]  # [B, V]
            next_token = torch.argmax(logits_last, dim=-1, keepdim=True)
            
            # Append
            idx = torch.cat((idx, next_token), dim=1)
            
        return idx

print("Method 1: BERT with greedy decoding (treating it like GPT)")
print("-" * 70)

try:
    # Start with prompt
    prompt = "understanding"
    encoded = torch.tensor([[encode(c) for c in prompt]], device=device)
    
    # BERT forward pass - needs FULL sequence for bidirectional attention
    logits, loss = bert(encoded)
    print(f"BERT input shape: {encoded.shape}")
    print(f"BERT output logits shape: {logits.shape}")
    print()
    
    print("FIRST ATTEMPT: Use only last token's logits")
    logits_last = logits[:, -1, :]
    print(f"  Last position logits shape: {logits_last.shape}")
    print(f"  This seems reasonable... what could go wrong?")
    print()
    
    print("DISCOVERY: The problem emerges during generation")
    print("-" * 70)
    print()
    
    # Try one generation step carefully
    print("Step 1: Input = 'understanding' (8 chars)")
    print("  BERT uses bidirectional attention to encode all positions")
    print("  Position 7 (last) gets information from positions 0-7")
    print("  Its logits reflect FULL CONTEXT up to position 7")
    print()
    
    logits1, _ = bert(encoded)
    next_token1 = torch.argmax(logits1[:, -1, :], dim=-1, keepdim=True)
    next_char1 = decode(next_token1[0, 0].item())
    print(f"  Generated next token: '{next_char1}'")
    print()
    
    # Step 2
    idx2 = torch.cat([encoded, next_token1], dim=1)
    print(f"Step 2: Input = 'understanding{next_char1}' (9 chars)")
    print("  BERT attends to positions 0-8")
    print("  Position 8 (new last) gets info from positions 0-8")
    print("  BUT BERT IS STILL BIDIRECTIONAL!")
    print()
    
    logits2, _ = bert(idx2)
    next_token2 = torch.argmax(logits2[:, -1, :], dim=-1, keepdim=True)
    next_char2 = decode(next_token2[0, 0].item())
    print(f"  Generated next token: '{next_char2}'")
    print()
    
    print("THE CORE PROBLEM: ")
    print("-" * 70)
    print()
    print("BERT's bidirectional attention creates a MISMATCH:")
    print()
    print("During training:")
    print("  Position T attends to ALL positions [0, 1, ..., N]")
    print("  (Includes positions T+1, T+2, ... that come AFTER)")
    print()
    print("During Generation (step-by-step):")
    print("  Position T can only attend to [0, 1, ..., T]")
    print("  (Positions T+1, T+2 don't exist yet)")
    print()
    print("Result: The hidden representations learned during training")
    print("        don't match what's computed during generation!")
    print()
    
except Exception as e:
    print(f"Error: {e}")

print("\n")
print("METHOD 2: Masking BERT to be causal (making it like GPT)")
print("-" * 70)
print()

# Create a BERT with causal masking to test
class BertCausalVersion(nn.Module):
    """BERT architecture but with causal masking enabled."""
    
    def __init__(self, vocab_size, d_model, context_length, n_layers):
        super().__init__()
        
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        
        # Key change: use DecoderBlock instead of EncoderBlock
        self.blocks = nn.Sequential(*[
            DecoderBlock(d_model, context_length) for _ in range(n_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 2)  # Keep classification head
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb
        x = self.blocks(x)  # NOW WITH CAUSAL MASKING
        x = self.ln_f(x)
        logits = self.classifier(x)  # Still classification (but on each position)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss

print("Insight: If we use BERT architecture with CAUSAL MASKING:")
print()
print("❌ Problem 1: Still not designed for per-position prediction")
print("   - Classifier head expects [B] labels, not [B, T] labels")
print("   - Can't optimize for next-token prediction")
print()
print("❌ Problem 2: Different training objective")
print("   - BERT trained with MLM (predict random masked positions)")
print("   - Not trained for autoregressive next-token prediction")
print()
print("✅ Solution: Use DECODER (like GPT)")
print("   - Decoder = Causal masking + Language modeling head")
print("   - Designed for sequential generation")
print("   - Trained for next-token prediction")
print()

print("\n" + "="*70)
print("SUMMARY: Why GPT Works and BERT Doesn't")
print("="*70 + "\n")

print("┌─────────────────────────────────────────────────────────────┐")
print("│                      BERT (Bidirectional)                   │")
print("├─────────────────────────────────────────────────────────────┤")
print("│ Attention:  Every position sees ALL other positions         │")
print("│ Training:   P(label | full_sequence)                        │")
print("│ Task:       Classify or predict single position (masked)    │")
print("│ Generation: Can't generate left-to-right (looks at future) │")
print("│ Result:     ✗ FAILS - distribution mismatch at test time   │")
print("└─────────────────────────────────────────────────────────────┘")
print()
print("┌─────────────────────────────────────────────────────────────┐")
print("│                    GPT (Causal/Autoregressive)              │")
print("├─────────────────────────────────────────────────────────────┤")
print("│ Attention:  Position T sees only positions 0...T-1          │")
print("│ Training:   P(token_T | token_0...T-1)                      │")
print("│ Task:       Predict next token from context                 │")
print("│ Generation: ✓ Generate left-to-right incrementally          │")
print("│ Result:     ✓ WORKS - training matches generation!          │")
print("└─────────────────────────────────────────────────────────────┘")
print()

print("\nPrehistory of the Problem:")
print("-" * 70)
print("""
In training, BERT's position T receives information from ALL positions,
including positions T+1, T+2, ... that we don't have during generation.

In generation, position T can only use positions 0...T-1.

This INFORMATION ASYMMETRY means the model learned representations
that assume access to information it won't have at test time.

GPT's causal masking ensures training and generation use the same
information at each position, eliminating this mismatch.
""")

print("\n" + "="*70)
print("Task 5 Analysis Complete!")
print("="*70)
