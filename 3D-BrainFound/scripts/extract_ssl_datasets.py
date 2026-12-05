#!/usr/bin/env python3
"""Extract MRI volumes from FOMO300K and MR-RATE archives."""

import argparse
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from tqdm import tqdm


def extract_dataset(source, destination, dataset, limit=None):

    source = Path(source).resolve()
    destination = Path(destination).resolve()

    if not source.is_dir():
        raise FileNotFoundError(source)

    archives = source.rglob("*.zip")

    counts = {
        "archives": 0,
        "extracted": 0,
        "existing": 0,
    }

    for archive in tqdm(archives, desc=dataset):

        if limit is not None and counts["archives"] >= limit:
            break

        counts["archives"] += 1

        with ZipFile(archive) as z:

            for member in z.infolist():

                if member.is_dir():
                    continue

                path = PurePosixPath(member.filename)

                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive member: {path}")

                if not path.name.endswith((".nii", ".nii.gz")):
                    continue

                if dataset == "MR-RATE":

                    if len(path.parts) != 3:
                        continue

                    if path.parts[1] != "img":
                        continue

                    relative = Path(*path.parts)

                else:

                    relative = (
                        archive.parent.relative_to(source)
                        / Path(*path.parts)
                    )

                output = destination / dataset / relative

                if output.is_file():
                    if output.stat().st_size == member.file_size:
                        counts["existing"] += 1
                        continue

                output.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                temporary = output.with_name(
                    output.name + ".partial"
                )

                with z.open(member) as src:
                    with temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

                if temporary.stat().st_size != member.file_size:
                    raise IOError(f"Incomplete extraction: {output}")

                temporary.replace(output)

                counts["extracted"] += 1

    print(f"\n{dataset}: {counts}")

    return counts


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("--fomo-root", type=Path, required=True)
    parser.add_argument("--mrrate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    extract_dataset(
        args.fomo_root,
        args.output,
        "FOMO300K",
        args.limit,
    )

    extract_dataset(
        args.mrrate_root,
        args.output,
        "MR-RATE",
        args.limit,
    )


if __name__ == "__main__":
    main()
