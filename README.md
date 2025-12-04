# SmolLM2-135M Implementation

This repository contains a complete implementation of the SmolLM2-135M language model, trained from scratch on a custom dataset. The model follows the Llama architecture and is designed to be efficient yet powerful for its size.

## Model Architecture

The model is implemented as a custom `SmolLM2` class (Llama-style) with the following structure:

```text
SmolLM2(
  (embed): Embedding(49152, 576)
  (layers): ModuleList(
    (0-29): ModuleDict(
      (attention): CausalSelfAttention(
        (wq): Linear(in_features=576, out_features=576, bias=False)
        (wk): Linear(in_features=576, out_features=192, bias=False)
        (wv): Linear(in_features=576, out_features=192, bias=False)
        (wo): Linear(in_features=576, out_features=576, bias=False)
      )
      (feed_forward): MLP(
        (gate_proj): Linear(in_features=576, out_features=1536, bias=False)
        (up_proj): Linear(in_features=576, out_features=1536, bias=False)
        (down_proj): Linear(in_features=1536, out_features=576, bias=False)
      )
      (attention_norm): RMSNorm()
      (ffn_norm): RMSNorm()
    )
  )
  (norm): RMSNorm()
)
```

## Key Features
- **Rotary Positional Embeddings (RoPE)**: Replaces absolute positional embeddings to better capture relative positions in the sequence.
- **RMSNorm**: A simplified normalization layer that improves training stability and convergence speed compared to LayerNorm.
- **SwiGLU Activation**: Uses the Swish activation function gated by a linear layer (GLU) in the MLP, offering better performance than standard ReLU or GeLU.
- **Grouped Query Attention (GQA)**: Reduces memory bandwidth usage during inference by sharing Key/Value heads across multiple Query heads.

## Technical Specifications

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| **Layers** | 30 | Number of transformer blocks |
| **Hidden Dimension** | 576 | Size of the embedding vector and hidden states |
| **Intermediate Size** | 1536 | Hidden dimension of the MLP feed-forward network |
| **Attention Heads** | 9 | Number of query heads |
| **KV Heads** | 3 | Number of key/value heads (GQA factor of 3) |
| **Vocabulary Size** | 49,152 | Number of unique tokens in the vocabulary |
| **Context Length** | 8,192 | Maximum sequence length the model can process |
| **RoPE Theta** | 100,000 | Base frequency for rotary embeddings |

## Architecture Components

### 1. Embeddings
The model uses a learnable embedding layer that maps token IDs to a 576-dimensional vector space. The output weights are tied to the embedding weights, reducing the total parameter count.

### 2. Causal Self-Attention
- **Mechanism**: Computes attention scores between queries and keys to weigh values.
- **RoPE**: Applied to queries and keys to inject positional information.
- **GQA**: The 9 query heads share 3 key/value heads, optimizing memory usage.
- **Flash Attention**: Utilizes `torch.nn.functional.scaled_dot_product_attention` for hardware-accelerated computation.

### 3. Feed-Forward Network (MLP)
A SwiGLU-based MLP consisting of three linear projections:
- **Gate Projection**: Maps input to intermediate size.
- **Up Projection**: Maps input to intermediate size.
- **Down Projection**: Maps the activated result back to the hidden dimension.
- **Activation**: Silu (Swish) applied to the gate projection.

### 4. Normalization
**RMSNorm** is applied before the attention block and before the feed-forward block (Pre-Norm architecture), as well as after the final layer.

## Parameter Breakdown

| Component | Formula | Calculation | Count |
|-----------|---------|-------------|-------|
| **Embeddings** | $V \times D$ | $49,152 \times 576$ | 28,311,552 |
| **Attention** (per layer) | $W_q, W_k, W_v, W_o$ | $D \times D + 2 \times (D \times D_{kv}) + D \times D$ | 884,736 |
| **MLP** (per layer) | $W_{gate}, W_{up}, W_{down}$ | $3 \times (D \times I)$ | 2,654,208 |
| **Layer Norms** (per layer) | $2 \times D$ | $2 \times 576$ | 1,152 |
| **Total per Layer** | | | 3,540,096 |
| **All Layers** | $30 \times \text{Layer}$ | $30 \times 3,540,096$ | 106,202,880 |
| **Final Norm** | $D$ | $576$ | 576 |
| **Total Parameters** | | | **134,515,008** |

**Total Parameters: ~135M**

### Layer-by-Layer Parameter Count
```text
Parameter count by layer type:
  SmolLM2                                 :  134,515,008 (100.00%)
  Linear                                  :  134,479,872 (99.97%)
  ModuleList                              :  106,202,880 (78.95%)
  ModuleDict                              :  106,202,880 (78.95%)
  MLP                                     :   79,626,240 (59.20%)
  Embedding                               :   28,311,552 (21.05%)
  CausalSelfAttention                     :   26,542,080 (19.73%)
  RMSNorm                                 :       35,136 ( 0.03%)
```

## Training Logs

The model was trained for 5000 steps, stopped, and then resumed for 50 more steps.

### Initial Training Logs (Steps 0-5000)
```
Step 0: Loss 385.6318
Step 100: Loss 3.2354
Step 200: Loss 8.2753
Step 300: Loss 2.4542
Step 400: Loss 2.4085

[Step 500] Generating text...
Prompt: 'The' -> Generated: The beoftht'smengeeneysherlt nowedsermbencering eete'
Prompt: 'Once upon a time' -> Generated: Once upon a timesendersse

Nokercy-al pase ten!

INThele, Int hoee
Prompt: 'In the future' -> Generated: In the futurenedest.

Thth bemowsenenen, maner
Kisseteerd.

CKI
Prompt: 'The secret to' -> Generated: The secret to urethen:
the qulleess tevedsee uroues
eftelt mes.
Step 500: Loss 2.2763
Step 600: Loss 2.0374
Step 700: Loss 1.9506
Step 800: Loss 1.9775
Step 900: Loss 1.8418

[Step 1000] Generating text...
Prompt: 'The' -> Generated: Thee brish?

DUCHIONUS:
'I by beak your?

BRIONIO:
Ca
Prompt: 'Once upon a time' -> Generated: Once upon a time heak dre
Your place maiss year my been, geseved a
Prompt: 'In the future' -> Generated: In the future,
Deave yearp you beked will
That you ma, pay spem
Prompt: 'The secret to' -> Generated: The secret to belse be used,
And be my my see,
be peryed, pervi
Step 1000: Loss 1.7906
Step 1100: Loss 1.7845
Step 1200: Loss 1.6999
Step 1300: Loss 1.5793
Step 1400: Loss 1.6328

[Step 1500] Generating text...
Prompt: 'The' -> Generated: The:
Detarn Lead father, and bettly by this
And great
Prompt: 'Once upon a time' -> Generated: Once upon a time
Give made beinder's longer
To dale devilexy honet
Prompt: 'In the future' -> Generated: In the future;
When then, day brother's fall makes herms
That f
Prompt: 'The secret to' -> Generated: The secret to your know, no than;
What hour cants that were hon
Step 1500: Loss 1.5288
Step 1600: Loss 1.4558
Step 1700: Loss 1.4366
Step 1800: Loss 1.3805
Step 1900: Loss 1.4480

[Step 2000] Generating text...
Prompt: 'The' -> Generated: The full apper; but slaught are so again'd up
both th
Prompt: 'Once upon a time' -> Generated: Once upon a time:
An you have more so fore, and from his fake the
Prompt: 'In the future' -> Generated: In the future no gail, and runt,
As if Which darest-for from hi
Prompt: 'The secret to' -> Generated: The secret to the flower,
For thwart to keeper to the proser's
Step 2000: Loss 1.4229
Step 2100: Loss 1.3751
Step 2200: Loss 1.3915
Step 2300: Loss 1.4077
Step 2400: Loss 1.4057

[Step 2500] Generating text...
Prompt: 'The' -> Generated: The is any defending.

First Citizen:
You have no dep
Prompt: 'Once upon a time' -> Generated: Once upon a time
Direhesion not the fit-son: man more in
By this o
Prompt: 'In the future' -> Generated: In the future if
That fortune assers; there wilt body the free

Prompt: 'The secret to' -> Generated: The secret to the nurtility the stir,
myself shephence, 'tis a
Step 2500: Loss 1.3530
Step 2600: Loss 1.3390
Step 2700: Loss 1.2243
Step 2800: Loss 1.3018
Step 2900: Loss 1.2280

[Step 3000] Generating text...
Prompt: 'The' -> Generated: Thereath This from minds are man sigh of, Angelo,
Tha
Prompt: 'Once upon a time' -> Generated: Once upon a time, Surab, away!
Spake fairer of light same passing 
Prompt: 'In the future' -> Generated: In the future.

KING LEWIS XI:
When, rebell, more increase.

KI
Prompt: 'The secret to' -> Generated: The secret to fire; my fearing, be pay
And power dish now?  KIN
Step 3000: Loss 1.2320
Step 3100: Loss 1.2508
Step 3200: Loss 1.1798
Step 3300: Loss 1.2613
Step 3400: Loss 1.1718

[Step 3500] Generating text...
Prompt: 'The' -> Generated: Theal and at Cousin years;
But shall be done to be bu
Prompt: 'Once upon a time' -> Generated: Once upon a time passage. Which before man.
The life should revers
Prompt: 'In the future' -> Generated: In the futures
Can no better adam beat.

MENENIUS:
Unough think
Prompt: 'The secret to' -> Generated: The secret to our that?

ANTONIO:
'Tis torrumney.

CORIOLANUS:

Step 3500: Loss 1.1360
Step 3600: Loss 1.1242
Step 3700: Loss 1.1459
Step 3800: Loss 1.0737
Step 3900: Loss 1.0694

[Step 4000] Generating text...
Prompt: 'The' -> Generated: Thee Bagot fear: whence comes
Nobles have seen so tol
Prompt: 'Once upon a time' -> Generated: Once upon a time
Whereof my attend tongue what made freence justic
Prompt: 'In the future' -> Generated: In the future here!---
For your harm! for all my fooward warran
Prompt: 'The secret to' -> Generated: The secret to question in From plewful.

BLAUNIUS:
Hence!

SICI
Step 4000: Loss 1.1010
Step 4100: Loss 1.0750
Step 4200: Loss 1.0747
Step 4300: Loss 0.9320
Step 4400: Loss 1.0011

[Step 4500] Generating text...
Prompt: 'The' -> Generated: The gilb the ancient old and unpeor'd,
Whether that s
Prompt: 'Once upon a time' -> Generated: Once upon a time
What lecturest for Cominius.

COMINIUS:
The accus
Prompt: 'In the future' -> Generated: In the future of this deep.

First Lord:
Still, you must substi
Prompt: 'The secret to' -> Generated: The secret to thee, and he
hear her the lamenting by my most wr
Step 4500: Loss 1.0248
Step 4600: Loss 1.0063
Step 4700: Loss 0.9318
Step 4800: Loss 1.0098
Step 4900: Loss 1.0063

[Step 5000] Generating text...
Prompt: 'The' -> Generated: The flowing may know my husband,
In this means me whe
Prompt: 'Once upon a time' -> Generated: Once upon a time
Of govern whither to his hope battle:
'Tis nothin
Prompt: 'In the future' -> Generated: In the future thee;
'Twould saint them so any my solemning
Have
Prompt: 'The secret to' -> Generated: The secret to my heart sick'd
By honest personation.
Why, thou
Step 5000: Loss 1.1658
```

### Resumption Logs (Steps 5001-5050)
```
!! Checkpoint found. Resuming from step 5000...
!! Resumed successfully. Training for 50 more steps.
!! Starting training from step 5001...
Step 5001: Loss 0.9711
Step 5010: Loss 0.9788
Step 5020: Loss 0.9937
Step 5030: Loss 0.9583
Step 5040: Loss 0.9003

[Step 5050] Generating text...
Prompt: 'The' -> Generated: The which should be blow'd our boarns will nine.

Sec
Prompt: 'Once upon a time' -> Generated: Once upon a time to shrew her.

GLOUCESTER:
And I could prevent th
Prompt: 'In the future' -> Generated: In the future from the unward number.

POMPEY:
A prize a bawd o
Prompt: 'The secret to' -> Generated: The secret to me,
No wish I can.

MARCIUS:
Hang, more all
Still
Step 5050: Loss 1.0365
Training Complete! Final 50 steps done.
```

## Usage
1. Install dependencies: `pip install torch numpy`
2. Run training: `python train.py`
