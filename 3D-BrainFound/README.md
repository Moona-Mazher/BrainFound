# 3D-BrainFound

**Self-supervised foundation model for volumetric brain MRI**

3D-BrainFound is a pretrained 3D Vision Transformer
for learning transferable representations from structural
brain MRI using DINOv2 self-supervised learning.

The repository provides pretrained encoder weights,
MRI preprocessing, feature extraction, self-supervised
pretraining, and downstream examples for classification,
regression and segmentation.

## Contents

- [Overview](#overview)
- [Model architecture](#model-architecture)
- [Installation](#installation)
- [Pretrained weights](#pretrained-weights)
- [Quick start](#quick-start)
- [Pretraining datasets](#pretraining-datasets)
- [Dataset preparation](#dataset-preparation)
- [Self-supervised training](#self-supervised-training)
- [Downstream applications](#downstream-applications)
- [NACC classification](#nacc-classification)
- [Verification](#verification)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

3D-BrainFound learns volumetric MRI representations
without requiring diagnostic or anatomical annotations
during self-supervised pretraining.

The pretrained encoder supports:

- Global image-level embeddings.
- Dense patch-level representations.
- Spatial feature maps.
- Frozen feature extraction and linear probing.
- End-to-end fine-tuning.
- Variable volumetric input resolutions.
- Classification, regression and segmentation.

### Overall framework

```mermaid
flowchart TD
    A[FOMO300K] --> C[Structural MRI selection]
    B[MR-RATE] --> C
    C --> D[MRI preprocessing]
    D --> E[Preprocessed MRI volumes]
    E --> F[DINOv2 self-supervised learning]
    F --> G[Pretrained 3D-BrainFound encoder]
    G --> H[Global embeddings]
    G --> I[Patch tokens]
    G --> J[Spatial feature maps]
    H --> K[Classification]
    H --> L[Regression]
    J --> M[Segmentation]

    classDef data fill:#e2e8f0,stroke:#64748b,color:#0f172a
    classDef process fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef task fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A,B data
    class C,D,E process
    class F,G,H,I,J model
    class K,L,M task
```

## Model architecture

| Property | Configuration |
|---|---|
| Backbone | ViT3D Medium |
| SSL framework | DINOv2 |
| Input channels | 1 |
| Reference input size | 160 x 160 x 160 |
| Patch size | 8 x 8 x 8 |
| Embedding dimension | 720 |
| Transformer depth | 16 |
| Attention heads | 10 |
| MLP ratio | 2.6667 |
| Encoder parameters | 105,924,720 |
| Positional embeddings | Absolute and rotary |
| Register tokens | 0 |
| Pretrained network | EMA teacher encoder |

The full student-teacher SSL model contains
257,931,392 parameters, of which 128,965,696
are trainable.

### Encoder architecture

```mermaid
flowchart TD
    A[3D MRI volume] --> B[3D patch projection]
    B --> C[8000 patch tokens at reference resolution]
    C --> D[Positional representations]
    D --> E[16 Transformer blocks]
    E --> F[720-dimensional patch representations]
    F --> G[Global average pooling]
    F --> H[Spatial reconstruction]
    G --> I[Global embedding B x 720]
    H --> J[Feature map B x 720 x 20 x 20 x 20]

    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d
    class B,C,D,E,F model
    class I,J output
```

### DINOv2 self-supervised learning

The SSL framework combines global representation
distillation, masked patch prediction and embedding
regularisation.

The training pipeline generates two global crops
and four local crops per MRI volume.

| Component | Configuration |
|---|---|
| Global crop size | 160 x 160 x 160 |
| Local crop size | 96 x 96 x 96 |
| Global crops | 2 |
| Local crops | 4 |
| Teacher update | Exponential moving average |
| Teacher momentum | 0.992 |
| DINO loss weight | 1.0 |
| iBOT loss weight | 1.0 |
| KoLeo loss weight | 0.1 |

```mermaid
flowchart TD
    A[Preprocessed MRI] --> B[Multi-crop augmentation]
    B --> C[Two global crops]
    B --> D[Four local crops]
    C --> E[Masked global crops]
    C --> F[Unmasked global crops]
    E --> G[Student encoder]
    D --> G
    F --> H[EMA teacher encoder]
    G --> I[Student projection heads]
    H --> J[Teacher projection heads]
    I --> K[DINO global loss]
    J --> K
    I --> L[iBOT masked patch loss]
    J --> L
    I --> M[KoLeo regularisation]
    K --> N[Combined SSL objective]
    L --> N
    M --> N
    N --> O[Student optimisation]
    O -. EMA update .-> H

    classDef student fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef teacher fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef loss fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    class G,I,O student
    class H,J teacher
    class K,L,M,N loss
```

## Installation

### Requirements

The reference environment was verified on:

- Linux ARM64.
- NVIDIA GH200 GPU.
- Python 3.11.7.
- PyTorch 2.5.1.
- CUDA 12.4 PyTorch runtime.
- Torchvision 0.20.1.

Other hardware and operating systems have not yet
been independently verified.

### Standard installation

After obtaining the repository:

```bash
git clone https://github.com/Moona-Mazher/BrainFound.git
cd BrainFound/3D-BrainFound

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install \
    torch==2.5.1 \
    torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124

python -m pip install \
    -r environment/requirements-verified.txt \
    torch==2.5.1 torchvision==0.20.1

python -m pip install -e . --no-deps

python -m pip check
```

Select the appropriate PyTorch build for your
hardware and operating system.

### Isambard-AI installation

```bash
bash environment/install_isambard.sh

source .venv-reproduction/bin/activate
```

After obtaining the pretrained weights, run:

```bash
bash environment/verify_installation.sh
```

The verification script requires a compatible GPU
and both pretrained checkpoints.

## Pretrained weights

Two encoder checkpoints have been exported from the
original EMA teacher network.

| Checkpoint | Epoch | Optimisation steps | Size |
|---|---:|---:|---:|
| Best SSL validation checkpoint | 73 | 109,500 | 404.2 MiB |
| Final checkpoint | 100 | 150,000 | 404.2 MiB |

Both checkpoints contain the same encoder architecture
and can be used interchangeably by the loading API.



Expected local file structure:

```text
weights/
    brainfound_vit3d_medium_best.pth
    brainfound_vit3d_medium_final.pth
```

### Download pretrained weights

The pretrained EMA teacher encoder weights are available on
[Hugging Face](https://huggingface.co/Moonaucl/3D-BrainFound).

| Checkpoint | Epoch | Download |
|---|---:|---|
| Best | 73 | [Download best weights](https://huggingface.co/Moonaucl/3D-BrainFound/resolve/main/brainfound_vit3d_medium_best.pth) |
| Final | 100 | [Download final weights](https://huggingface.co/Moonaucl/3D-BrainFound/resolve/main/brainfound_vit3d_medium_final.pth) |

Both checkpoints contain the pretrained ViT-3D Medium encoder
with 105,924,720 parameters.

Download using the Hugging Face CLI:

```bash
python -m pip install huggingface_hub

mkdir -p weights

hf download Moonaucl/3D-BrainFound brainfound_vit3d_medium_best.pth brainfound_vit3d_medium_final.pth --local-dir weights
```

### Checkpoint integrity

SHA-256 checksums:

```text
Best:
5e1edb63b34992987eeae2bf5923a1c19c1c312aae667f7eebbcbd879bbfbbc2

Final:
c8153d1c58ecf856e7732d3dea1b04e41c38b0d8bcc2e9cfbcefb61d6b6b0e6e
```

Verify downloaded files:

```bash
sha256sum weights/*.pth
```

Detailed checkpoint metadata is available in
[`metadata/`](metadata/).

The exported checkpoints were verified by strict
state-dictionary loading and exact tensor equality
against their source EMA teacher encoders.

## Quick start

### Load the pretrained model

```python
import torch
from brainfound import load_pretrained

device = "cuda" if torch.cuda.is_available() else "cpu"

model = load_pretrained(
    "weights/brainfound_vit3d_medium_final.pth",
    device=device,
    freeze=True,
)
```

### Extract global embeddings

```python
x = torch.randn(
    1, 1, 160, 160, 160,
    device=device,
)

with torch.inference_mode():
    embedding = model.forward_pooled(x)

print(embedding.shape)
# torch.Size([1, 720])
```

### Extract patch tokens and spatial features

```python
with torch.inference_mode():

    tokens, keep_indices = model.forward_tokens(x)

    spatial_features = model.forward_features(x)

print(tokens.shape)
# torch.Size([1, 8000, 720])

print(spatial_features.shape)
# torch.Size([1, 720, 20, 20, 20])
```

### Dynamic input resolutions

The encoder supports compatible spatial dimensions
that are divisible by the patch size.

The following resolutions were tested:

| Input size | Patch tokens |
|---|---:|
| 96 x 96 x 96 | 1,728 |
| 128 x 128 x 128 | 4,096 |
| 160 x 160 x 160 | 8,000 |
| 192 x 192 x 192 | 13,824 |
| 128 x 160 x 192 | 7,680 |
| 160 x 192 x 160 | 9,600 |
| 192 x 192 x 160 | 11,520 |

The first six resolutions were tested using both
checkpoints in FP32 and BF16. The final resolution
was additionally exercised in real MRI classification.

Larger volumes require additional computational
resources.

### Extract features from a real MRI

For an MRI already resampled to 1 mm isotropic spacing:

```python
import torch

from downstream.common.preprocessing.mri import (
    preprocess_mri,
)

image = preprocess_mri(
    "T1.nii.gz",
    (192, 192, 160),
)

x = torch.as_tensor(
    image,
    dtype=torch.float32,
).unsqueeze(0).to(device)

with torch.inference_mode():
    embedding = model.forward_pooled(x)

print(embedding.shape)
# torch.Size([1, 720])
```

The downstream preprocessing utility performs
nonzero cropping, intensity normalisation and
symmetric padding.

It expects 1 mm isotropic input and does not
automatically resample arbitrary NIfTI images.

## Pretraining datasets

3D-BrainFound was pretrained using structural MRI
data derived from FOMO300K and MR-RATE.

### FOMO300K

A large-scale brain MRI collection for foundation
model development.

Dataset access:

https://huggingface.co/datasets/FOMO-MRI/FOMO300K

### MR-RATE

A large-scale brain MRI collection containing
multiple structural MRI sequences.

Dataset access:

https://huggingface.co/datasets/Forithmus/MR-RATE

### Downloading the datasets

Review the original dataset terms and obtain any
required access permissions before downloading.

Install the Hugging Face Hub client:

```bash
python -m pip install huggingface_hub
```

Authenticate if required:

```bash
hf auth login
```

Download the datasets:

```bash
hf download FOMO-MRI/FOMO300K \
    --repo-type dataset \
    --local-dir data/FOMO300K

hf download Forithmus/MR-RATE \
    --repo-type dataset \
    --local-dir data/MR-RATE
```

These are illustrative download commands.
Dataset repository identifiers, access requirements
and current archive layouts should be confirmed
against the official dataset documentation.

The download commands themselves have not been
independently tested in the release environment.

The datasets are not redistributed with this
repository.

## Dataset preparation

The preparation pipeline supports extraction,
manifest generation, MRI preprocessing and
training/validation split generation.

### Step 1: Extract MRI archives

```bash
python scripts/extract_ssl_datasets.py \
    --fomo-root data/FOMO300K \
    --mrrate-root data/MR-RATE \
    --output data/extracted
```

For a small extraction pilot, add:

```bash
--limit 2
```

The limit applies to the number of archives
processed per source.

### Step 2: Configure dataset paths

```bash
export BRAINFOUND_RAW="$PWD/brainfound_raw"

export BRAINFOUND_PREPROCESSED="$PWD/brainfound_preprocessed"

export BRAINFOUND_RESULTS="$PWD/brainfound_results"
```

### Step 3: Generate the dataset manifest

```bash
python scripts/prepare_ssl_dataset.py \
    --extracted-root data/extracted \
    --raw-root "$BRAINFOUND_RAW"
```

The generated manifest follows a hierarchical
dataset, subject or study, session and image
structure.

MR-RATE selection currently includes T1-weighted,
T2-weighted and FLAIR MRI, excluding SWI.

The FOMO300K modality selection is implemented
in the preparation script.

The current selection rules provide a functional
pretraining pipeline but are not yet certified
to reproduce every historical training image.

### Step 4: Prepare the preprocessing plan

```bash
mkdir -p \
    "$BRAINFOUND_PREPROCESSED/Dataset501__MRIFoundation"

cp configs/preprocessing/nnsslPlans.json \
    "$BRAINFOUND_PREPROCESSED/Dataset501__MRIFoundation/"
```

The supplied plan preserves the original MRI
preprocessing configuration.

### Step 5: Preprocess MRI volumes

```bash
python scripts/preprocess_dataset.py \
    --dataset Dataset501__MRIFoundation \
    --configuration onemmiso \
    --plans nnsslPlans \
    --num-processes 4 \
    --part 0 \
    --total-parts 1
```

The preprocessing pipeline includes:

- MRI loading using SimpleITK.
- Nonzero cropping.
- Z-score intensity normalisation.
- Resampling to 1 mm isotropic spacing.
- Compressed volume storage.
- Associated preprocessing properties.

The preprocessing plan contains historical
architecture-related fields. The actual DINOv2
training crop size is determined by the training
data configuration and is 160 x 160 x 160.

### Step 6: Generate training and validation splits

```bash
python scripts/prepare_training_split.py \
    --preprocessed-root "$BRAINFOUND_PREPROCESSED" \
    --mrrate-mapping data/MR-RATE/splits.csv \
    --val-subjects 1000 \
    --seed 12345 \
    --output "$BRAINFOUND_PREPROCESSED/splits.json"
```

For a small pilot, use `--val-subjects 1`.

FOMO300K images are grouped by dataset-qualified
subject identifiers. MR-RATE studies are grouped
by patient_uid using the official splits.csv.

All studies belonging to the same MR-RATE patient
are assigned to the same generated split.
Official MR-RATE test patients are excluded by
default from newly generated SSL splits.

The official mapping contains 98,334 studies
from 83,425 patients, including 5,000 test patients.
No patient overlap was found across the official
MR-RATE partitions.

Cross-dataset patient duplication has not been
independently assessed.

## Self-supervised training

### Single-GPU smoke test

```bash
python scripts/train.py \
    --dataset-root "$BRAINFOUND_PREPROCESSED" \
    --plan "$BRAINFOUND_PREPROCESSED/Dataset501__MRIFoundation/nnsslPlans.json" \
    --configuration onemmiso \
    --split-file "$BRAINFOUND_PREPROCESSED/splits.json" \
    --method dinov2 \
    --backbone vit3d_medium \
    --training-config smoke \
    --batch-size 2 \
    --num-workers 2 \
    --output-dir brainfound_results/smoke
```

The smoke configuration performs two training
iterations and one validation iteration.

The KoLeo objective requires at least two samples
in the effective global batch.

### Longer pretraining

```bash
python scripts/train.py \
    --dataset-root "$BRAINFOUND_PREPROCESSED" \
    --plan "$BRAINFOUND_PREPROCESSED/Dataset501__MRIFoundation/nnsslPlans.json" \
    --configuration onemmiso \
    --split-file "$BRAINFOUND_PREPROCESSED/splits.json" \
    --method dinov2 \
    --backbone vit3d_medium \
    --training-config to100 \
    --batch-size 2 \
    --num-workers 8 \
    --output-dir brainfound_results/pretraining
```

Adjust the training configuration, batch size,
worker count and GPU resources for your system.

The supplied configurations support new
pretraining experiments. They should not be
interpreted as an exact reconstruction of the
historical training and resumption schedule.

### Checkpoint resumption

Resume a previous run by adding:

```bash
--resume brainfound_results/pretraining/checkpoint_latest.pth
```

The training checkpoint restores model weights,
optimizer state, scheduler state, epoch, global
step and training history.

Use the same training configuration when
continuing an interrupted experiment.

Exact bitwise reproducibility after interruption
is not guaranteed because random-number-generator
and data-loader states are not fully restored.

### Export the pretrained encoder

The encoder export utility is provided in:

```text
scripts/export_pretrained.py
```

Run:

```bash
python scripts/export_pretrained.py --help
```

The utility extracts the EMA teacher backbone
and verifies strict loading and tensor equality.

## Downstream applications

```mermaid
flowchart TD
    A[Pretrained encoder weights] --> C[3D-BrainFound]
    B[Input MRI] --> P[MRI preprocessing]
    P --> C
    C --> D[Frozen encoder]
    C --> E[Full fine-tuning]
    D --> F[Global embeddings]
    E --> F
    D --> G[Spatial feature maps]
    E --> G
    F --> H[Classification head]
    F --> I[Regression head]
    G --> J[Segmentation decoder]

    classDef model fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef task fill:#dcfce7,stroke:#16a34a,color:#14532d
    class C,D,E model
    class H,I,J task
```

### Quick-start examples

```bash
python downstream/examples/quickstart.py \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --device cuda
```

### Classification

```bash
python downstream/examples/train_example.py \
    --task classification \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --mode linear_probe \
    --num-classes 3 \
    --precision bf16 \
    --steps 3 \
    --device cuda
```

### Regression

```bash
python downstream/examples/train_example.py \
    --task regression \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --mode finetune \
    --precision bf16 \
    --steps 3 \
    --device cuda
```

### Segmentation

```bash
python downstream/examples/train_example.py \
    --task segmentation \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --mode finetune \
    --num-classes 3 \
    --precision bf16 \
    --steps 3 \
    --device cuda
```

These examples use synthetic inputs and targets
to demonstrate the model interfaces and gradient
flow.

For segmentation, `linear_probe` denotes a frozen
encoder with a trainable lightweight decoder,
rather than a strictly linear prediction head.

The segmentation decoder is an illustrative
implementation, not a clinically validated
segmentation model.

## NACC classification

A practical MRI classification example is provided
using data from the National Alzheimer's
Coordinating Center (NACC).

Official dataset access:

https://naccdata.org/

Users must obtain their own approved access to
the NACC data.

### Classification targets

| Diagnosis | Class index |
|---|---:|
| Cognitively normal (CN) | 0 |
| Mild cognitive impairment (MCI) | 1 |
| Alzheimer's disease (AD) | 2 |

### Dataset organisation

Prepare separate training and validation CSV files.

Required columns:

```csv
subject_id,acquisition_id,diagnosis,image_path
example001,scan001,CN,example001/T1.nii.gz
example002,scan002,MCI,example002/T1.nii.gz
example003,scan003,AD,example003/T1.nii.gz
```

The example identifiers above are synthetic.

Image paths can be relative to the dataset root
or absolute paths.

The MRI files must already have 1 mm isotropic
spacing and fit the target dimensions after
nonzero cropping.

Training and validation subjects must not overlap.

### Frozen-encoder classification

```bash
python -m downstream.classification.train_nacc \
    --data-root /path/to/NACC \
    --train-csv /path/to/train.csv \
    --val-csv /path/to/val.csv \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --mode linear_probe \
    --epochs 30 \
    --batch-size 1 \
    --num-workers 4 \
    --precision bf16 \
    --output-dir brainfound_results/nacc_linear
```

### Full fine-tuning

```bash
python -m downstream.classification.train_nacc \
    --data-root /path/to/NACC \
    --train-csv /path/to/train.csv \
    --val-csv /path/to/val.csv \
    --checkpoint weights/brainfound_vit3d_medium_final.pth \
    --mode finetune \
    --epochs 30 \
    --batch-size 1 \
    --num-workers 4 \
    --head-lr 0.001 \
    --encoder-lr 0.00001 \
    --precision bf16 \
    --output-dir brainfound_results/nacc_finetune
```

### Functional pilot

To run a small functional test, add:

```bash
--samples-per-class 4
```

and set `--epochs 1`.

Both frozen-encoder and full fine-tuning modes
were successfully tested on real NACC MRI.

### Evaluation

The example reports:

- Accuracy.
- Balanced accuracy.
- Macro F1 score.
- Macro one-versus-rest AUC.
- Confusion matrix.
- Training and validation loss.

The best checkpoint is selected according to
validation balanced accuracy.

This is a standalone demonstration trainer,
not a published benchmark protocol. A separate
held-out test cohort is required for scientific
performance evaluation.

## Verification

The following functional checks were completed
on the reference NVIDIA GH200 environment.

| Verification | Status |
|---|---|
| Strict pretrained weight loading | Passed |
| Exact source encoder tensor equality | Passed |
| Original versus standalone encoder inference | Passed |
| FP32 and BF16 GPU inference | Passed |
| Dynamic input resolutions | Passed |
| Frozen and full classification training | Passed |
| Frozen and full regression training | Passed |
| Frozen and full segmentation training | Passed |
| DINOv2 student optimisation | Passed |
| EMA teacher updates | Passed |
| DINO and iBOT centre updates | Passed |
| Raw MRI archive extraction pilot | Passed |
| MRI preprocessing pilot | 24/24 passed |
| End-to-end standalone SSL pilot | Passed |
| Checkpoint saving and resumption | Passed |
| Real NACC classification pilot | Passed |
| Clean dependency installation | Passed |
| Editable package installation | Passed |
| Multi-GPU standalone verification | Passed (2 GPUs) |
| Distributed checkpoint verification | Passed |
| MR-RATE patient-grouped split pilot | Passed |

The functional checks establish software
correctness for the tested workflows, not
clinical accuracy or model superiority.

## Repository structure

```text
3D-BrainFound/
├── brainfound/
│   ├── backbones/
│   ├── methods/
│   ├── data/
│   ├── imageio/
│   ├── preprocessing/
│   ├── plans/
│   ├── training/
│   ├── transforms/
│   └── pretrained.py
├── configs/
│   ├── backbones/
│   ├── methods/
│   ├── data/
│   ├── preprocessing/
│   └── training/
├── downstream/
│   ├── classification/
│   ├── regression/
│   ├── segmentation/
│   ├── common/
│   └── examples/
├── environment/
├── metadata/
├── scripts/
├── tests/
├── pyproject.toml
└── README.md
```

## Limitations

- The model is intended for research use.
- Clinical diagnostic performance is not established.
- The historical pretraining dataset selection and
  training schedule are not fully reconstructed.
- New MR-RATE splits use the official patient
  mapping. Historical checkpoint patient-level
  separation has not been retrospectively verified.
- Cross-dataset patient duplication has not been
  independently assessed.
- Distributed training has been functionally
  verified on two GPUs; larger-scale distributed
  configurations have not yet been tested.
- Regression and segmentation examples use
  synthetic targets for functional demonstration.
- Full-dataset downstream performance is not
  established by the small functional pilots.
- The verified installation is specific to the
  reference Linux ARM64 environment.
- Editable installation has been verified;
  standalone wheel distribution has not.

## Acknowledgements

This work builds on developments in self-supervised
representation learning, DINOv2, Vision Transformers,
volumetric medical image analysis and MRI preprocessing.

We acknowledge the original developers and contributors
of the upstream software and datasets, including
DINOv2, EVA-related implementations, timm, nnU-Net,
FOMO300K, MR-RATE and NACC.

Detailed upstream software attribution and dataset
acknowledgement requirements will be completed
before public release.

## License

Public release and pretrained weight redistribution
are subject to completion of the applicable software,
institutional and dataset licensing review.

Dataset access remains governed by the original
dataset providers' terms.
