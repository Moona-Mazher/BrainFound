"""Quickstart examples for all downstream tasks."""

import argparse

import torch

from brainfound import load_pretrained
from downstream.classification import BrainFoundClassifier
from downstream.regression import BrainFoundRegressor
from downstream.segmentation import BrainFoundSegmenter


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="weights/brainfound_vit3d_medium_final.pth",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    torch.manual_seed(12345)

    x = torch.randn(
        1, 1, 160, 160, 160,
        device=args.device,
    )

    print("Input:", tuple(x.shape))

    # -----------------------------------------------
    # 1. Pretrained feature extraction
    # -----------------------------------------------

    encoder = load_pretrained(
        checkpoint=args.checkpoint,
        device=args.device,
        freeze=True,
    )

    with torch.inference_mode():

        embeddings = encoder.forward_pooled(x)
        tokens, _ = encoder.forward_tokens(x)
        features = encoder.forward_features(x)

    print("\nFEATURE EXTRACTION")
    print("Global embedding:", tuple(embeddings.shape))
    print("Patch tokens:", tuple(tokens.shape))
    print("Spatial features:", tuple(features.shape))

    assert embeddings.shape == (1, 720)
    assert tokens.shape == (1, 8000, 720)
    assert features.shape == (1, 720, 20, 20, 20)

    del encoder, embeddings, tokens, features

    # -----------------------------------------------
    # 2. Classification
    # -----------------------------------------------

    classifier = BrainFoundClassifier(
        checkpoint=args.checkpoint,
        num_classes=3,
        freeze_encoder=True,
    ).to(args.device).eval()

    with torch.inference_mode():
        logits = classifier(x)

    assert logits.shape == (1, 3)
    assert torch.isfinite(logits).all()

    print("\nCLASSIFICATION")
    print("Logits:", tuple(logits.shape))
    print("Probabilities:", logits.softmax(dim=1))

    del classifier, logits

    # -----------------------------------------------
    # 3. Regression
    # -----------------------------------------------

    regressor = BrainFoundRegressor(
        checkpoint=args.checkpoint,
        num_outputs=1,
        freeze_encoder=True,
    ).to(args.device).eval()

    with torch.inference_mode():
        prediction = regressor(x)

    assert prediction.shape == (1, 1)
    assert torch.isfinite(prediction).all()

    print("\nREGRESSION")
    print("Prediction:", tuple(prediction.shape))

    del regressor, prediction

    # -----------------------------------------------
    # 4. Segmentation
    # -----------------------------------------------

    segmenter = BrainFoundSegmenter(
        checkpoint=args.checkpoint,
        num_classes=3,
        freeze_encoder=True,
    ).to(args.device).eval()

    with torch.inference_mode():
        logits = segmenter(x)
        prediction = logits.argmax(dim=1)

    assert logits.shape == (1, 3, 160, 160, 160)
    assert prediction.shape == (1, 160, 160, 160)
    assert torch.isfinite(logits).all()

    print("\nSEGMENTATION")
    print("Logits:", tuple(logits.shape))
    print("Prediction:", tuple(prediction.shape))

    print("\nALL DOWNSTREAM EXAMPLES PASSED")


if __name__ == "__main__":
    main()
