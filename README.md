# SHSO: Selective Hidden-State Obfuscation

Privacy-preserving LLM inference using layer-selective noise injection to protect sensitive activations during distributed inference.

**Core idea**: Add Gaussian noise to privacy-critical layers (early layers containing lexical/semantic info) while leaving task-level layers unchanged.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Implementation Progress

### Stage 0: Baseline Single-Device Inference ✅

**Status:** Complete

**What was implemented:**

- Model loading and initialization (OpenLLaMA 3B)
- End-to-end inference pipeline
- Basic forward hooks to observe hidden states
- Token prediction and decoding

**Model**: OpenLLaMA 3B (26 layers)
**Privacy-critical layers**: First 8 layers (early 1/3)
**Mechanism**: Inject Gaussian noise `h_obf = h + ε` where `ε ~ N(0, σ²)`

### Key Functions

```python
# Define which layers are privacy-critical
L_priv = num_layers // 3  # First third of model

# Apply noise to privacy-critical layers
def make_shso_hook(layer_idx):
    def hook(module, input, output):
        h = output[0]
        if layer_idx < L_priv:
            noise = torch.randn_like(h) * sigma
            h = h + noise
        return (h,) + output[1:]
    return hook

# Run inference with configurable noise level
predicted_token, logits, hidden_states = run_inference(
    prompt="what color is the sky",
    sigma_value=0.05,
    use_shso=True
)
```

### Testing SHSO (Stages 3-5)

5. **Cell 11**: Define SHSO hook function with noise injection
6. **Cell 25**: Run experiment comparing baseline vs SHSO across sigma values
   - Tests σ = [0.0, 0.01, 0.05, 0.1, 0.2]
   - Shows how noise affects predictions
   - Demonstrates privacy-accuracy tradeoff
7. **Cell 28**: Collect privacy data for attack simulation
   - Logs multiple prompts with different sigma values
   - Stores hidden states from privacy-critical layers
   - Prepares data for reconstruction attack evaluation

### Expected Results

- **Baseline (σ=0.0)**: "what color is the sky" → "in" (or similar)
- **Low noise (σ=0.01-0.05)**: Similar predictions, slight variation
- **High noise (σ=0.1-0.2)**: May produce different tokens, demonstrating privacy protection

## Key Findings (Verified)

### Model Architecture

- **Total layers**: 26 transformer layers
- **Privacy-critical layers**: First 8 layers (0-7)
- **Hidden dimension**: 3200
- **Typical sequence length**: 5-10 tokens for test prompts

### SHSO Mechanism Validated

- ✅ Noise injection works correctly at privacy-critical layers
- ✅ Non-critical layers remain unmodified
- ✅ Model remains functional with obfuscation enabled
- ✅ Privacy-accuracy tradeoff is observable and tunable

### Implementation Insights

1. **Hook placement matters**: Forward hooks must return modified outputs to affect downstream layers
2. **Tuple structure critical**: PyTorch layers return tuples; must preserve structure
3. **Layer indexing essential**: Cannot selectively obfuscate without explicit layer tracking
4. **Memory management**: Logging only privacy-critical layers prevents memory overflow
5. **CPU offloading**: Moving logged tensors to CPU prevents GPU OOM for large datasets

## Parameters

- **L_priv**: Number of privacy-critical layers (default: first 1/3 of model)
- **σ**: Noise standard deviation (range: 0.01 - 0.2)

## Threat Model

Honest-but-curious edge devices that follow the protocol but log intermediate activations to attempt token reconstruction. No collusion or active attacks.

## Next Steps

- Reconstruction attack simulation (embedding-based recovery)
- Privacy metrics (token recovery rate, cosine similarity)
- Multi-device distributed inference simulation
- Privacy-accuracy tradeoff evaluation
  sequentially:

1. **Cells 1-6**: Setup model and define privacy-critical layers
2. **Cell 25**: Test different noise levels (change `sigma_to_test` and re-run)
3. **Cell 28**: Collect privacy data for attack simulation

### Expected Behavior

- **σ = 0.0**: Baseline (no privacy protection)
- **σ = 0.01-0.05**: Similar predictions with slight variation
- **σ = 0.1-0.2**: Noticeable changes (stronger privacy, potential accuracy loss)
# distributed-llm-inference-system
