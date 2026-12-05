"""3D-BrainFound pretrained encoder inference example."""

import argparse
import torch
from brainfound import load_pretrained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    model = load_pretrained(
        args.checkpoint,
        device=args.device,
        freeze=True,
    )

    model.eval()

    x = torch.randn(
        1, 1, 160, 160, 160,
        device=args.device,
    )

    with torch.inference_mode():
        embedding = model.forward_pooled(x)
        tokens, _ = model.forward_tokens(x)
        features = model.forward_features(x)

    assert embedding.shape == (1, 720)
    assert tokens.shape == (1, 8000, 720)
    assert features.shape == (1, 720, 20, 20, 20)

    for output in (embedding, tokens, features):
        assert torch.isfinite(output).all()

    print("Device:", args.device)
    print("Global embedding:", embedding.shape)
    print("Patch tokens:", tokens.shape)
    print("Spatial features:", features.shape)
    print("INFERENCE PASSED")


if __name__ == "__main__":
    main()
