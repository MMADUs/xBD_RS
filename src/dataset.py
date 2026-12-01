# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

import json
import os

import cv2
import numpy as np
import torch
from shapely import wkt
from torch.utils.data import Dataset

DAMAGE_MAP = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
}

# patch grid: (row_start, row_end, col_start, col_end)
PATCH_COORDS = [
    (0, 512, 0, 512),  # top-left
    (0, 512, 512, 1024),  # top-right
    (512, 1024, 0, 512),  # bottom-left
    (512, 1024, 512, 1024),  # bottom-right
]


class XBDDataset(Dataset):
    """Load xBD images and stage-specific segmentation targets.

    Localization samples contain a pre-disaster image and a binary mask made
    from every pre-disaster building footprint. Damage samples contain either
    a post-disaster image or a pre/post image pair and a five-class mask made
    from the post-disaster annotations.

    Args:
        root:
            dataset split directory containing ``images`` and ``labels``
        input_mode:
            use only the post-disaster image or concatenate pre/post images
        target_mode:
            build binary localization targets or multiclass damage targets
        patch_division:
            split each 1024 x 1024 sample into four 512 x 512 patches
        transform:
            Albumentations transform applied to images and masks
        ignore_index:
            target value assigned to buildings with unknown damage subtypes
    """

    NUM_CLASSES = 5  # 0 = background, 1-4 = damage levels
    PATCH_SIZE = 512
    IMAGE_SIZE = 1024
    NUM_PATCHES = len(PATCH_COORDS)  # 4

    def __init__(
        self,
        root: str,
        input_mode: str = "post",
        target_mode: str = "damage",
        patch_division=False,
        transform=None,
        ignore_index: int = -1,
    ):
        self.root = root
        self.transform = transform
        self.patch_division = patch_division
        self.input_mode = input_mode
        self.target_mode = target_mode
        self.ignore_index = ignore_index

        if self.input_mode not in {"post", "pre_post"}:
            raise ValueError(
                f"input_mode must be 'post' or 'pre_post', got {input_mode!r}"
            )

        if self.target_mode not in {"localization", "damage"}:
            raise ValueError(
                "target_mode must be 'localization' or 'damage', "
                f"got {target_mode!r}"
            )

        img_dir = os.path.join(root, "images")
        label_dir = os.path.join(root, "labels")

        valid_ext = (".png", ".jpg", ".jpeg")

        self.samples: list[dict[str, str | None]] = []

        for filename in sorted(os.listdir(img_dir)):
            # skip if not supported image format
            if not filename.lower().endswith(valid_ext):
                continue

            # skip if post disaster does not exist (no disaster result)
            if "_post_disaster" not in filename:
                continue

            stem = os.path.splitext(filename)[0]
            post_path = os.path.join(img_dir, filename)
            post_label_path = os.path.join(label_dir, stem + ".json")
            pre_filename = filename.replace("_post_disaster", "_pre_disaster")
            pre_stem = os.path.splitext(pre_filename)[0]
            pre_path = os.path.join(img_dir, pre_filename)
            pre_label_path = os.path.join(label_dir, pre_stem + ".json")

            if self.target_mode == "damage" and not os.path.isfile(
                post_label_path
            ):
                continue

            needs_pre_image = (
                self.target_mode == "localization"
                or self.input_mode == "pre_post"
            )
            if needs_pre_image and not os.path.isfile(pre_path):
                continue

            if self.target_mode == "localization" and not os.path.isfile(
                pre_label_path
            ):
                continue

            self.samples.append(
                {
                    "post_path": post_path,
                    "pre_path": pre_path,
                    "post_label_path": post_label_path,
                    "pre_label_path": pre_label_path,
                }
            )

        # self._index maps flat idx -> (sample_idx, patch_idx)
        if self.patch_division:
            # each sample expands into NUM_PATCHES entries
            self._index: list[tuple[int, int]] = [
                (s, p)
                for s in range(len(self.samples))
                for p in range(self.NUM_PATCHES)
            ]
        else:
            # each sample is a single entry, patch_idx unused
            self._index: list[tuple[int, int]] = [
                (s, 0) for s in range(len(self.samples))
            ]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        sample_idx, patch_idx = self._index[idx]
        sample = self.samples[sample_idx]

        if self.target_mode == "localization":
            image = self._load_image(sample["pre_path"])
            pre_image = None
            mask = self._load_localization_mask(sample["pre_label_path"])
        else:
            image = self._load_image(sample["post_path"])
            pre_image = (
                self._load_image(sample["pre_path"])
                if self.input_mode == "pre_post"
                else None
            )
            mask = self._load_damage_mask(sample["post_label_path"])

        if self.patch_division:
            row_0, row_1, col_0, col_1 = PATCH_COORDS[patch_idx]

            image = image[row_0:row_1, col_0:col_1]

            if pre_image is not None:
                pre_image = pre_image[row_0:row_1, col_0:col_1]

            mask = mask[row_0:row_1, col_0:col_1]

        if self.transform:
            if pre_image is not None:
                augmented = self.transform(
                    image=image,
                    pre_image=pre_image,
                    mask=mask,
                )

                image = torch.cat(
                    [augmented["pre_image"], augmented["image"]],
                    dim=0,
                )
            else:
                augmented = self.transform(image=image, mask=mask)
                image = augmented["image"]

            mask = augmented["mask"]
        elif pre_image is not None:
            image = np.concatenate([pre_image, image], axis=2)

        return image, mask

    def _load_image(self, path: str) -> np.ndarray:
        """
        Load image as RGB uint8 (H, W, 3)
        """
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_features(self, path: str) -> list[dict]:
        """Load polygon features from an xBD label file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data["features"]["xy"]

    def _fill_geometry(self, mask, geometry, value):
        """Rasterize a Polygon or MultiPolygon into a target mask."""
        if geometry.is_empty:
            return

        polygons = (
            geometry.geoms
            if geometry.geom_type == "MultiPolygon"
            else (geometry,)
        )

        for polygon in polygons:
            if polygon.is_empty or polygon.geom_type != "Polygon":
                continue

            exterior = np.asarray(polygon.exterior.coords, dtype=np.int32)
            cv2.fillPoly(mask, [exterior.reshape(-1, 1, 2)], value)

            for interior in polygon.interiors:
                hole = np.asarray(interior.coords, dtype=np.int32)
                cv2.fillPoly(mask, [hole.reshape(-1, 1, 2)], 0)

    def _load_localization_mask(self, path: str) -> np.ndarray:
        """Build a binary mask from every pre-disaster building footprint."""
        mask = np.zeros((self.IMAGE_SIZE, self.IMAGE_SIZE), dtype=np.int32)

        for feature in self._load_features(path):
            geometry = wkt.loads(feature["wkt"])
            self._fill_geometry(mask, geometry, 1)

        return mask

    def _load_damage_mask(self, path: str) -> np.ndarray:
        """Build a damage mask from post-disaster building annotations."""
        mask = np.zeros((self.IMAGE_SIZE, self.IMAGE_SIZE), dtype=np.int32)

        for feature in self._load_features(path):
            subtype = feature.get("properties", {}).get("subtype", "")
            class_id = DAMAGE_MAP.get(subtype)
            target_value = (
                class_id if class_id is not None else self.ignore_index
            )

            geometry = wkt.loads(feature["wkt"])
            self._fill_geometry(mask, geometry, target_value)

        return mask

    def get_num_images(self) -> int:
        """
        Number of raw images (before patching)
        """
        return len(self.samples)

    def get_class_names(self) -> dict[int, str]:
        """
        Maps class id -> damage label
        """
        return {
            0: "background",
            **{v: k for k, v in DAMAGE_MAP.items()},
        }

    # def get_patch_coords(self) -> list[tuple[int, int, int, int]]:
    #     """Returns the (r0, r1, c0, c1) crop coordinates for each patch slot."""
    #     return PATCH_COORDS
