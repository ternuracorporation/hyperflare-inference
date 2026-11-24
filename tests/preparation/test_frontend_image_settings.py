# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for extended QwenImageSettings fields under ImageProcessorSpec."""

import pytest

from ignition.preparation.frontend import (
    ImageProcessorSpec,
    QwenPositionScheme,
    QwenResizeKernel,
    image_settings,
)


def _qwen_spec(extra_payload):
    def _extract(_image, model):
        base = {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": model["image_token_id"],
            "video_token_id": model["video_token_id"],
        }
        base.update(extra_payload)
        return base

    return ImageProcessorSpec(profile="qwen", requires_preprocessor=False, extract=_extract)


def test_qwen_optional_fields_default_omitted_and_bailing_populated():
    model = {"image_token_id": 157157, "video_token_id": 157161}

    default_out = image_settings({}, model, _qwen_spec({
        "position_scheme": QwenPositionScheme.CORNER_MAX,
        "resize_kernel": QwenResizeKernel.TORCHVISION_BICUBIC,
    }))
    assert default_out == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 157157,
            "video_token_id": 157161,
        }
    }

    bailing_out = image_settings({}, model, _qwen_spec({
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "position_scheme": QwenPositionScheme.CENTERED_STEP,
        "resize_kernel": QwenResizeKernel.PILLOW_BICUBIC,
    }))
    assert bailing_out == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 157157,
            "video_token_id": 157161,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "position_scheme": int(QwenPositionScheme.CENTERED_STEP),
            "resize_kernel": int(QwenResizeKernel.PILLOW_BICUBIC),
        }
    }


def test_qwen_optional_fields_reject_partial_or_invalid_values():
    model = {"image_token_id": 157157, "video_token_id": 157161}

    with pytest.raises(ValueError, match="together"):
        image_settings({}, model, _qwen_spec({"image_mean": [0.5, 0.5, 0.5]}))
    with pytest.raises(ValueError, match="image_std"):
        image_settings({}, model, _qwen_spec({
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.0, 0.5],
        }))
    with pytest.raises(ValueError, match="QwenPositionScheme"):
        image_settings({}, model, _qwen_spec({"position_scheme": 99}))
    with pytest.raises(ValueError, match="QwenResizeKernel"):
        image_settings({}, model, _qwen_spec({"resize_kernel": True}))
