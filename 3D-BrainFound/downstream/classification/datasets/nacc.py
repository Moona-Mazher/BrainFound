"""NACC structural MRI classification dataset."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from downstream.common.preprocessing.mri import preprocess_mri


LABEL_MAP = {"CN": 0, "MCI": 1, "AD": 2}


class NACCDataset(Dataset):

    def __init__(
        self,
        root,
        manifest,
        input_shape=(192, 192, 160),
        samples_per_class=None,
        seed=42,
    ):

        self.root = Path(root)
        self.input_shape = tuple(input_shape)

        df = pd.read_csv(
            manifest,
            dtype={"subject_id": str, "acquisition_id": str},
        )

        required = {
            "subject_id",
            "acquisition_id",
            "diagnosis",
            "image_path",
        }

        if not required.issubset(df.columns):
            raise ValueError("Missing required manifest columns")

        if df[list(required)].isna().any().any():
            raise ValueError("Missing manifest values")

        if not set(df["diagnosis"]).issubset(LABEL_MAP):
            raise ValueError("Unknown diagnosis label")

        if samples_per_class is not None:
            df = pd.concat([
                group.sample(
                    n=min(samples_per_class, len(group)),
                    random_state=seed,
                )
                for _, group in df.groupby("diagnosis")
            ])

        self.records = df.reset_index(drop=True)

        self.labels = [
            LABEL_MAP[x] for x in self.records["diagnosis"]
        ]

        self.subjects = set(self.records["subject_id"])

        self.paths = [
            self.root / Path(x)
            for x in self.records["image_path"]
        ]

        missing = sum(not p.is_file() for p in self.paths)

        if missing:
            raise FileNotFoundError(
                f"{missing} MRI images are missing"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        image = preprocess_mri(
            self.paths[index],
            self.input_shape,
        )

        image = torch.as_tensor(
            image, dtype=torch.float32
        )

        expected = (1, *self.input_shape)

        if tuple(image.shape) != expected:
            raise ValueError(
                f"Expected {expected}, got {image.shape}"
            )

        return image, self.labels[index]
