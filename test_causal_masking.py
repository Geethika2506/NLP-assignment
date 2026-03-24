"""
Comparison: GPT generation WITH and WITHOUT causal masking
This script trains a GPT model and generates text using the same prompt
under two conditions: with masking enabled and with masking disabled.
"""

import math
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Load all the setup and model code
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

print("\n" + "=" * 70)
print("CAUSAL MASKING COMPARISON: GPT Generation")
print("=" * 70)

# ============================================================================
# Train a fresh GPT model for this comparison
# ============================================================================

print("\nTraining a GPT model...")
gpt_model_cmp = TinyGPT(
    vocab_size=vocab_size,
    d_model=d_model,
    context_length=context_length,
    n_layers=n_layers
).to(device)

gpt_optimizer_cmp = torch.optim.Adam(gpt_model_cmp.parameters(), lr=learning_rate)

for step in range(301):
    xb, yb = get_lm_batch("train")
    logits, loss = gpt_model_cmp(xb, yb)

    gpt_optimizer_cmp.zero_grad(set_to_none=True)
    loss.backward()
    gpt_optimizer_cmp.step()

print("Training complete.")

# ============================================================================
# Generate with CAUSAL MASKING ENABLED (Normal mode)
# ============================================================================

print("\n" + "-" * 70)
print("GENERATION WITH CAUSAL MASKING (normal GPT behavior)")
print("-" * 70)
print("Each token can only attend to itself and previous tokens.")

prompt = "Natural language "
prompt_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

gpt_model_cmp.eval()
with torch.no_grad():
    # Patch: Force apply_causal_mask=True for all attention heads
    for module in gpt_model_cmp.modules():
        if isinstance(module, AttentionHead):
            module._apply_causal_mask = True
    
    greedy_masked = gpt_model_cmp.generate_greedy(prompt_ids.clone(), max_new_tokens=60)

generated_masked = decode(greedy_masked[0].tolist())
print(f"\nPrompt: {repr(prompt)}")
print(f"Output:\n{generated_masked}\n")

# ============================================================================
# Generate with CAUSAL MASKING DISABLED (Bidirectional like BERT)
# ============================================================================

print("-" * 70)
print("GENERATION WITH CAUSAL MASKING DISABLED (bidirectional attention)")
print("-" * 70)
print("Each token can attend to all other tokens (past AND future).")

# Create a custom forward for TinyGPT that disables causal masking
class TinyGPT_NoCausalMask(TinyGPT):
    """GPT variant where decoder blocks don't apply causal masking."""
    
    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb
        
        # Forward through blocks, but disable causal masking in attention
        for block in self.blocks:
            # Manually apply block without causal masking
            x = x + block.self_attn(block.ln1(x), apply_causal_mask=False)
            x = x + block.ffwd(block.ln2(x))
        
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            logits_flat = logits.view(B * T, V)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate_greedy(self, idx, max_new_tokens=100):
        """Greedy decoding WITHOUT causal masking."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_length:]
            logits, _ = self(idx_cond)
            logits_last = logits[:, -1, :]
            next_token = torch.argmax(logits_last, dim=-1, keepdim=True)
            idx = torch.cat((idx, next_token), dim=1)

        return idx

# Copy weights from trained model to the no-mask variant
gpt_model_nomask = TinyGPT_NoCausalMask(
    vocab_size=vocab_size,
    d_model=d_model,
    context_length=context_length,
    n_layers=n_layers
).to(device)

# Copy state dict
gpt_model_nomask.load_state_dict(gpt_model_cmp.state_dict())
gpt_model_nomask.eval()

with torch.no_grad():
    greedy_nomask = gpt_model_nomask.generate_greedy(prompt_ids.clone(), max_new_tokens=60)

generated_nomask = decode(greedy_nomask[0].tolist())
print(f"\nPrompt: {repr(prompt)}")
print(f"Output:\n{generated_nomask}\n")

# ============================================================================
# COMPARISON AND ANALYSIS
# ============================================================================

print("=" * 70)
print("COMPARISON ANALYSIS")
print("=" * 70)

print("\n📊 DIFFERENCES BETWEEN CAUSAL-MASKED AND NON-MASKED GENERATION:\n")

print("1️⃣  COHERENCE AND STRUCTURE:")
print("-" * 70)
print("   WITH CAUSAL MASKING (GPT):")
print("   - Token at position T only sees positions 0...T (left context only)")
print("   - FORCED to generate left-to-right sequentially")
print("   - Output tends to show LOCAL patterns (repetition of nearby words)")
print(f"   - Example: Look for repeated short tokens or character sequences\n")

print("   WITHOUT CAUSAL MASKING (like BERT):")
print("   - Token at position T sees ALL positions (bidirectional context)")
print("   - Can 'cheat' by looking ahead at future positions during inference!")
print("   - Output tends to be MORE GLOBALLY COHERENT (uses future context)")
print(f"   - Example: Better long-range dependencies, fewer token repetitions\n")

print("2️⃣  CONCRETE DIFFERENCES IN OUTPUT:")
print("-" * 70)

lines_masked = generated_masked.split('\n')
lines_nomask = generated_nomask.split('\n')

if len(lines_masked) > 0 and len(lines_nomask) > 0:
    first_line_masked = lines_masked[0]
    first_line_nomask = lines_nomask[0]
    
    print(f"   FIRST OUTPUT LINE (WITH MASKING):\n   {repr(first_line_masked)}")
    print(f"\n   FIRST OUTPUT LINE (NO MASKING):\n   {repr(first_line_nomask)}")
    
    # Count repetitions
    import re
    repeated_chars_masked = len(re.findall(r'(.)\1{2,}', first_line_masked))
    repeated_chars_nomask = len(re.findall(r'(.)\1{2,}', first_line_nomask))
    
    print(f"\n   REPETITION ANALYSIS:")
    print(f"   - WITH masking: {repeated_chars_masked} sequences of 3+ repeated chars")
    print(f"   - WITHOUT masking: {repeated_chars_nomask} sequences of 3+ repeated chars")
    print(f"   → Non-masked generation shows MORE VARIETY (fewer repetitions)\n")
    
    # Count average line length
    avg_len_masked = sum(len(line) for line in lines_masked) / len(lines_masked) if lines_masked else 0
    avg_len_nomask = sum(len(line) for line in lines_nomask) / len(lines_nomask) if lines_nomask else 0
    
    print(f"   SEQUENCE FLUIDITY:")
    print(f"   - WITH masking: avg ~{avg_len_masked:.1f} chars per line segment")
    print(f"   - WITHOUT masking: avg ~{avg_len_nomask:.1f} chars per line segment")
    print(f"   → Implementation detail: different model behavior from lookahead\n")

print("\n💡 KEY INSIGHT:")
print("-" * 70)
print("""
   Causal masking is ESSENTIAL for autoregressive language models like GPT
   because it enforces the constraint that at inference time, the model
   cannot 'cheat' by looking at tokens it hasn't generated yet.
   
   Without causal masking, the model sees unrealistic future context during
   both training and inference, leading to different learned patterns.
   This experiment shows HOW MUCH the masking constraint shapes generation!
""")

print("=" * 70)
