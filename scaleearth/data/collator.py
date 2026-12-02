"""Batch collation: pad the token streams, concatenate the image patches and
carry the per-sample GSD pair to the model as tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence

import torch

IGNORE_INDEX = -100


@dataclass
class GSDVQACollator:
    pad_token_id: int

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [x["input_ids"] for x in instances], batch_first=True, padding_value=self.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [x["labels"] for x in instances], batch_first=True, padding_value=IGNORE_INDEX
        )
        lengths = torch.tensor([x["input_ids"].shape[0] for x in instances])
        attention_mask = torch.arange(input_ids.shape[1])[None, :] < lengths[:, None]

        batch = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "gsd_lo": torch.tensor([x["gsd_lo"] for x in instances], dtype=torch.float32),
            "gsd_hi": torch.tensor([x["gsd_hi"] for x in instances], dtype=torch.float32),
            "image_counts": torch.tensor([x["image_counts"] for x in instances], dtype=torch.long),
            "source_ids": torch.tensor([x.get("source_ids", 0) for x in instances], dtype=torch.long),
        }
        pixels = [x["pixel_values"] for x in instances if "pixel_values" in x]
        if pixels:
            batch["pixel_values"] = torch.cat(pixels, dim=0)
            batch["image_grid_thw"] = torch.cat(
                [x["image_grid_thw"] for x in instances if "image_grid_thw" in x], dim=0
            )
        return batch
