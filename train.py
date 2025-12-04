import torch
import os
import random
import numpy as np
from model import SmolLM2, SmolLM2Config

# --- Configuration ---
BATCH_SIZE = 8  # Adjust for your GPU memory
BLOCK_SIZE = 512 # Reduced from 2048 for faster assignment training
MAX_STEPS = 5050 # 5000 + 50
CHECKPOINT_STEP = 5000
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Speedups ---
torch.set_float32_matmul_precision('high') # TF32

# --- Dataset (Dummy for illustration, use your input.txt) ---
with open('input-1.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = 49152 # Force SmolLM2 vocab size
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi.get(c, 0) for c in s] # Simple tokenizer
decode = lambda l: ''.join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long)

def get_batch():
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

# --- Initialize ---
config = SmolLM2Config()
model = SmolLM2(config)
model.to(DEVICE)

# Speedup: Compile
# model = torch.compile(model) # Disabled for Windows compatibility 

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS)
scaler = torch.cuda.amp.GradScaler() # Mixed Precision

# --- Resume Logic ---
start_step = 0
if os.path.exists("checkpoint_5000.pt"):
    print("!! Checkpoint found. Resuming from step 5000...")
    checkpoint = torch.load("checkpoint_5000.pt")
    
    # Load all states
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    # Load RNG states
    torch.set_rng_state(checkpoint['rng_state'])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])
    
    start_step = checkpoint['step'] + 1 # Increment to start from next step
    
    print("!! Loaded states:")
    print(f"   - Model weights")
    print(f"   - Optimizer state")
    print(f"   - Scheduler state")
    print(f"   - RNG states (CPU & CUDA)")
    print(f"   - Global Step: {checkpoint['step']} (Resuming from {start_step})")
    
    print(f"!! Resumed successfully. Training for {MAX_STEPS - start_step + 1} more steps.")
    print(f"!! Starting training from step {start_step}...")

# --- Training Loop ---
model.train()
for step in range(start_step, MAX_STEPS + 1):
    
    # 1. Prediction Generation (Every 500 steps or at the end)
    if step % 500 == 0 or step == MAX_STEPS:
        model.eval()
        
        # Calculate metrics
        batches_per_epoch = len(data) // (BATCH_SIZE * BLOCK_SIZE)
        grad_accum = 1 # Implicit in this simple loop
        effective_batch_size = BATCH_SIZE * grad_accum
        warmup_steps = 0 # Not implemented in current scheduler
        
        print(f"\n[Step {step}] Training Metrics:")
        print(f"   - Max steps: {MAX_STEPS}")
        print(f"   - Batch size: {BATCH_SIZE}")
        print(f"   - Batches per epoch: {batches_per_epoch}")
        print(f"   - Gradient accumulation: {grad_accum}")
        print(f"   - Effective batch size: {effective_batch_size}")
        print(f"   - Warmup steps: {warmup_steps}")

        print(f"\n[Step {step}] Generating text...")
        with torch.no_grad():
            # Generate 50 tokens with multiple prompts
            prompts = ["The", "Once upon a time", "In the future", "The secret to"]
            for prompt in prompts:
                context = torch.tensor([encode(prompt)], dtype=torch.long, device=DEVICE)
                for _ in range(50):
                    logits, _ = model(context)
                    logits = logits[:, -1, :]
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    context = torch.cat((context, next_token), dim=1)
                print(f"Prompt: '{prompt}' -> Generated: {decode(context[0].tolist())}")
        model.train()

    # 2. Checkpoint & STOP at 5000
    if step == CHECKPOINT_STEP and start_step < CHECKPOINT_STEP:
        print(f"\n[Step {step}] Saving checkpoint and STOPPING as requested.")
        torch.save({
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'loss': loss.item(),
        }, f"checkpoint_{step}.pt")
        print("!! SYSTEM EXIT. Please run the script again to finish the last 50 steps !!")
        exit()

    # 3. Standard Step
    xb, yb = get_batch()
    
    with torch.cuda.amp.autocast(): # Mixed Precision
        logits, loss = model(xb, yb)
    
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    # Log every 100 steps before checkpoint, every 10 steps after
    log_interval = 100 if step < CHECKPOINT_STEP else 10
    if step % log_interval == 0 or step == start_step:
        print(f"Step {step}: Loss {loss.item():.4f}")

print("Training Complete! Final 50 steps done.")