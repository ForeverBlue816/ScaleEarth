"""Shared fixtures: a randomly initialised, CPU-sized Qwen3-VL."""

import pytest
import torch

IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653
PATCH_DIM = 3 * 2 * 16 * 16  # channels * temporal_patch * patch * patch


def make_tiny_qwen3vl(seed: int = 0):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(seed)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=151936,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=4096,
            rope_scaling={"mrope_section": [2, 3, 3], "rope_type": "default", "mrope_interleaved": True},
        ),
        vision_config=dict(
            depth=4,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=256,
            deepstack_visual_indexes=[1, 2],
        ),
    )
    model = Qwen3VLForConditionalGeneration(config)
    model.config.use_cache = False
    return model


def make_batch(grids=((1, 4, 6),), image_counts=None, n_text=5, n_answer=3, seed=0):
    """Token + patch tensors for a batch with the given image grids (t, h, w).

    ``image_counts`` gives the number of images per sample (default: one each).
    """
    g = torch.Generator().manual_seed(seed)
    image_counts = image_counts or [1] * len(grids)
    rows, labels, k = [], [], 0
    for count in image_counts:
        ids = []
        for _ in range(count):
            t, h, w = grids[k]
            k += 1
            ids += [VISION_START_ID] + [IMAGE_TOKEN_ID] * (t * h * w // 4) + [VISION_END_ID]
        ids += torch.randint(1000, 5000, (n_text,), generator=g).tolist()
        answer = torch.randint(1000, 5000, (n_answer,), generator=g).tolist()
        rows.append(torch.tensor(ids + answer))
        labels.append(torch.tensor([-100] * len(ids) + answer))
    input_ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
    lab = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    lengths = torch.tensor([len(r) for r in rows])
    attention_mask = torch.arange(input_ids.shape[1])[None] < lengths[:, None]
    n_patches = sum(t * h * w for t, h, w in grids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": lab,
        "pixel_values": torch.randn(n_patches, PATCH_DIM, generator=g),
        "image_grid_thw": torch.tensor(grids),
        "image_counts": torch.tensor(image_counts),
    }


@pytest.fixture()
def tiny_base():
    return make_tiny_qwen3vl()


@pytest.fixture()
def tiny_model(tiny_base):
    from scaleearth.models import ScaleEarthConfig, ScaleEarthModel

    return ScaleEarthModel(tiny_base, ScaleEarthConfig(rank=8))
