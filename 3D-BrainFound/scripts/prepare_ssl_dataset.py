#!/usr/bin/env python3
"""Build a unified SSL manifest from extracted MRI datasets."""

import argparse
import json
from pathlib import Path
from collections import Counter

DATASET_NAME = "Dataset501__MRIFoundation"

MRRATE_MODALITIES = {
    "flair": "FLAIR",
    "t1w": "T1w",
    "t2w": "T2w",
}

# Conservative structural MRI selection for new datasets.
FOMO_MODALITIES = {
    "t1w": "T1w",
    "t2w": "T2w",
    "flair": "FLAIR",
    "mp2rage": "MP2RAGE",
    "mprage": "MPRAGE",
    "t1map": "T1map",
    "t2map": "T2map",
    "pdw": "PDw",
}


def nifti_stem(path):
    return path.name.removesuffix(".gz").removesuffix(".nii")


def iter_nifti(root):
    for path in root.rglob("*"):
        if path.is_file() and path.name.endswith(
            (".nii", ".nii.gz")
        ):
            yield path


def build_manifest(root):

    manifest = {
        "collection_index": 501,
        "collection_name": DATASET_NAME,
        "datasets": {},
    }

    counts = Counter()
    skipped = Counter()
    identifiers = set()

    def add_image(ds, subject, session, path, modality, info):

        identifier = (ds, subject, session, path.name)

        if identifier in identifiers:
            raise ValueError(f"Duplicate image: {identifier}")

        identifiers.add(identifier)

        source = info["source"]

        dataset_info = {
            "name": ds,
            "description": "Structural brain MRI for SSL.",
            "parent_collection": source,
        }

        if source == "MR-RATE":
            dataset_info["selected_modalities"] = [
                "FLAIR", "T1w", "T2w"
            ]

        dataset = manifest["datasets"].setdefault(ds, {
            "dataset_index": ds,
            "dataset_info": dataset_info,
            "name": None,
            "subjects": {},
        })

        subject_entry = dataset["subjects"].setdefault(
            subject, {
                "subject_id": subject,
                "subject_info": None,
                "sessions": {},
            }
        )

        session_entry = subject_entry["sessions"].setdefault(
            session, {
                "session_id": session,
                "session_info": None,
                "images": [],
            }
        )

        session_entry["images"].append({
            "associated_masks": {
                "anatomy_mask": None,
                "anonymization_mask": None,
            },
            "image_info": info,
            "image_path": str(path.resolve()),
            "modality": modality,
            "name": path.name,
        })

        counts[source] += 1
        counts[f"{source}/{modality}"] += 1

    fomo = root / "FOMO300K"

    for path in iter_nifti(fomo):

        parts = path.relative_to(fomo).parts

        if len(parts) < 5:
            skipped["FOMO: unexpected path"] += 1
            continue

        ds = parts[0]

        subject = next(
            (p for p in parts[1:-1] if p.startswith("sub-")),
            None,
        )

        session = next(
            (p for p in parts[1:-1] if p.startswith("ses-")),
            None,
        )

        if subject is None or session is None:
            skipped["FOMO: missing subject/session"] += 1
            continue

        if "anat" not in parts[:-1]:
            skipped["FOMO: non-anatomical"] += 1
            continue

        stem = nifti_stem(path)
        suffix = stem.split("_")[-1].lower()
        modality = FOMO_MODALITIES.get(suffix)

        if modality is None:
            skipped[f"FOMO: {suffix}"] += 1
            continue

        add_image(
            ds, subject, session, path, modality,
            {
                "case_id": (
                    f"FOMO_{ds}_{subject}_{session}_"
                    f"{path.parent.name}_{stem}"
                ),
                "original_directory": path.parent.name,
                "source": "FOMO300K",
                "source_dataset": ds,
            },
        )

    mrrate = root / "MR-RATE"

    for path in iter_nifti(mrrate):

        parts = path.relative_to(mrrate).parts

        if len(parts) != 3 or parts[1] != "img":
            skipped["MR-RATE: non-image"] += 1
            continue

        sid = parts[0]
        stem = nifti_stem(path)

        prefix = sid + "_"

        if not stem.startswith(prefix):
            skipped["MR-RATE: unexpected filename"] += 1
            continue

        tokens = stem[len(prefix):].lower().split("-")

        modality = MRRATE_MODALITIES.get(tokens[0])

        if modality is None:
            skipped[f"MR-RATE: {tokens[0]}"] += 1
            continue

        if len(tokens) != 3 or tokens[1] != "raw":
            skipped["MR-RATE: unexpected acquisition"] += 1
            continue

        if tokens[2] not in {"axi", "cor", "sag"}:
            skipped["MR-RATE: unexpected orientation"] += 1
            continue

        add_image(
            "MR-RATE",
            f"sub-{sid}",
            "ses-DEFAULT",
            path,
            modality,
            {
                "case_id": f"MRRATE_{sid}_{stem}",
                "orientation": tokens[2].upper(),
                "source": "MR-RATE",
            },
        )

    print("\nSelected images:")
    for key, value in sorted(counts.items()):
        print(key, value)

    print("\nExcluded images:")
    for key, value in sorted(skipped.items()):
        print(key, value)

    print("\nTotal images:", len(identifiers))

    if not identifiers:
        raise RuntimeError("No eligible MRI images found")

    return manifest


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--extracted-root", type=Path, required=True
    )

    parser.add_argument(
        "--raw-root", type=Path, required=True
    )

    args = parser.parse_args()

    for source in ("FOMO300K", "MR-RATE"):
        if not (args.extracted_root / source).is_dir():
            raise FileNotFoundError(
                args.extracted_root / source
            )

    manifest = build_manifest(args.extracted_root)

    output = (
        args.raw_root / DATASET_NAME / "pretrain_data.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x") as f:
        json.dump(manifest, f, indent=2)

    print("\nManifest saved:", output)


if __name__ == "__main__":
    main()
