# 3D-BrainFound Model Card

## Model details

| Property | Configuration |
|---|---|
| Model | 3D-BrainFound |
| Architecture | ViT3D Medium |
| Pretraining | DINOv2 |
| Encoder parameters | 105,924,720 |
| Embedding dimension | 720 |
| Input channels | 1 |
| Reference resolution | 160 x 160 x 160 |
| Patch size | 8 x 8 x 8 |
| Transformer depth | 16 |
| Attention heads | 10 |
| Exported network | EMA teacher encoder |

## Training data

Structural brain MRI derived from FOMO300K
and MR-RATE.

The original datasets are not redistributed.

New MR-RATE training splits use the official
patient-to-study mapping and exclude official
test patients by default.

Historical patient-level separation and exact
training population reconstruction remain
unverified.

## Pretrained checkpoints

Two pretrained encoder checkpoints are prepared
for release:

- Best SSL validation checkpoint: epoch 73,
  109,500 optimisation steps.
- Final checkpoint: epoch 100,
  150,000 optimisation steps.

Both checkpoints contain 373 state tensors.

Strict loading and exact tensor equality
against the source EMA teacher encoders
have been verified.

See metadata/ for checkpoint provenance,
architecture configuration and SHA-256 checksums.

## Intended use

3D-BrainFound is intended for research involving:

- Brain MRI representation learning.
- Global and patch-level feature extraction.
- Transfer learning and linear probing.
- Disease classification research.
- Regression research.
- Anatomical segmentation research.

## Out-of-scope use

The model is not intended for autonomous
clinical diagnosis, treatment decisions,
patient triage or deployment as a validated
medical device.

## Evaluation and verification

Completed functional verification includes:

- Exact source encoder equivalence.
- FP32 and BF16 GPU inference.
- Dynamic volumetric input resolutions.
- Frozen-encoder and full fine-tuning.
- Classification, regression and segmentation.
- Complete raw MRI preprocessing.
- Single-GPU DINOv2 pretraining.
- Two-GPU distributed DINOv2 pretraining.
- Checkpoint saving and resumption.
- Patient-grouped MR-RATE split generation.
- Real MRI classification using NACC.
- Clean environment and editable installation.

These functional tests establish software
behaviour for the tested workflows, not
clinical effectiveness or model superiority.

## Bias and generalisation

Performance may vary with scanner manufacturer,
MRI acquisition protocol, demographics,
age, disease prevalence and preprocessing.

Population-specific performance and potential
biases require independent assessment.

## Reproducibility

The reference environment was verified using:

- Linux ARM64.
- Python 3.11.7.
- PyTorch 2.5.1.
- CUDA 12.4 PyTorch runtime.
- NVIDIA GH200 GPUs.

Single-GPU and two-GPU training were verified.

Exact historical training reconstruction,
larger-scale distributed training and
full-dataset downstream scientific evaluation
remain unverified.

## License and availability

Software and pretrained weights are subject
to applicable institutional, upstream software
and dataset licensing requirements.

Pretrained weight redistribution and public
hosting are pending confirmation.
