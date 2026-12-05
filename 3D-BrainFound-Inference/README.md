# 3D-BrainFound

A pretrained volumetric brain MRI foundation model based on
a 3D Vision Transformer and DINOv2 self-supervised learning.

## Pretrained model

Model weights and detailed specifications are available on
[Hugging Face](https://huggingface.co/Moonaucl/3D-BrainFound).

## Installation

```bash
pip install -r requirements.txt
pip install huggingface_hub
```

## Download pretrained weights

```bash
hf download Moonaucl/3D-BrainFound brainfound_vit3d_medium_best.pth --local-dir weights
```

## Quick start

```python
import torch
from brainfound import load_pretrained

device = "cuda" if torch.cuda.is_available() else "cpu"

model = load_pretrained(
    "weights/brainfound_vit3d_medium_best.pth",
    device=device,
    freeze=True,
)

x = torch.randn(1, 1, 160, 160, 160, device=device)

with torch.inference_mode():
    embedding = model.forward_pooled(x)
    tokens, _ = model.forward_tokens(x)
    features = model.forward_features(x)

print(embedding.shape)
print(tokens.shape)
print(features.shape)
```

Expected output:

```text
torch.Size([1, 720])
torch.Size([1, 8000, 720])
torch.Size([1, 720, 20, 20, 20])
```

## Run the inference example

```bash
python example.py \
    --checkpoint weights/brainfound_vit3d_medium_best.pth \
    --device cuda
```

## Available representations

| Representation | Shape | Applications |
|---|---|---|
| Global embedding | [B, 720] | Classification, regression and clustering |
| Patch tokens | [B, 8000, 720] | Local representation analysis |
| Spatial features | [B, 720, 20, 20, 20] | Segmentation and dense prediction |

The example uses synthetic input for functional demonstration.
Real brain MRI inputs require appropriate preprocessing.

## Intended use

This model is intended for research purposes and is not
a clinically validated medical device.

This release provides the pretrained encoder and inference
utilities only.
