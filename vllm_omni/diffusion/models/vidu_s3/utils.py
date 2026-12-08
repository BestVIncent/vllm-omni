# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small, dependency-free utilities for the Vidu S3 pipeline.

Contents
--------
* **Collectives** — sequence/head all-gather and all-to-all helpers used by the
  Mini (token-parallel) and Pro (head-parallel) denoisers.  All take an
  explicit ``ProcessGroup`` so the model never needs to know which vLLM-Omni
  parallel group it was bound to.
* **Requests** — dataclasses passed from the pipeline into the backbone and
  refiner ``infer()`` methods.
* **Timeline** — prompt-timeline JSON parsing (``[{"start", "end", "prompt"}]``
  or a plain string).
* **Watermark** — the mandatory "AI-generated" stamp applied to output frames.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from vllm_omni.platforms import current_omni_platform

_GPU_DEVICE_TYPES = frozenset({"cuda", "musa"})


def resolve_gpu_device(
    device: str | int | torch.device | None = None,
    *,
    default: str | None = None,
) -> torch.device:
    """Resolve *device* to a ``torch.device``, honoring the active Omni platform."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device(device)
        return torch.device("cuda", device)
    if device is None:
        if default is not None:
            return torch.device(default)
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device()
        return torch.device("cuda")
    return torch.device(device)


def is_gpu_device(device: torch.device) -> bool:
    """Return True for supported Triton GPU accelerator devices (CUDA/ROCm and MUSA)."""
    return device.type in _GPU_DEVICE_TYPES


def is_gpu_tensor(tensor: Tensor) -> bool:
    """Return True when *tensor* resides on a supported Triton GPU accelerator."""
    return tensor.is_cuda or is_gpu_device(tensor.device)


def is_gpu_collective_backend(backend: str) -> bool:
    """Return True for supported GPU distributed collective backends (NCCL/RCCL and MCCL)."""
    allowed = {str(dist.Backend.NCCL)}
    mccl = getattr(dist.Backend, "MCCL", None)
    if mccl is not None:
        allowed.add(str(mccl))
    else:
        allowed.add("mccl")
    return str(backend).lower() in {b.lower() for b in allowed}


# ===========================================================================
# Collectives
# ===========================================================================


def sequence_counts(total: int, group: dist.ProcessGroup | None) -> tuple[int, ...]:
    """Per-rank token counts, distributing the remainder to the leading ranks."""
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    if group is None:
        return value
    counts = sequence_counts(value.shape[0], group)
    rank = dist.get_rank(group)
    return value.narrow(0, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=group)
        return gathered
    padded = value.new_zeros((width, *value.shape[1:]))
    padded[: value.shape[0]] = value
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    dist.all_gather_into_tensor(gathered, padded, group=group)
    return torch.cat([gathered[rank * width : rank * width + count] for rank, count in enumerate(counts)])


def reduce_scatter_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, value.contiguous(), group=group)
        return output
    padded = value.new_zeros((len(counts), width, *value.shape[1:]))
    start = 0
    for rank, count in enumerate(counts):
        padded[rank, :count] = value[start : start + count]
        start += count
    output = value.new_empty((width, *value.shape[1:]))
    dist.reduce_scatter_tensor(output, padded.flatten(0, 1).contiguous(), group=group)
    return output[: counts[dist.get_rank(group)]]


def sequence_to_heads(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    send = value.reshape(local, size, heads, *tail).movedim(1, 0).contiguous()
    send = send.reshape(size * local, heads, *tail)
    output = value.new_empty((sum(counts), heads, *tail))
    dist.all_to_all_single(
        output,
        send,
        output_split_sizes=list(counts),
        input_split_sizes=[local] * size,
        group=group,
    )
    return output


def heads_to_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    output = value.new_empty((size * local, *value.shape[1:]))
    dist.all_to_all_single(
        output,
        value.contiguous(),
        output_split_sizes=[local] * size,
        input_split_sizes=list(counts),
        group=group,
    )
    output = output.reshape(size, local, *value.shape[1:]).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


def gather_heads(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    """Gather head bands while retaining a replicated full token sequence."""
    if group is None:
        return value
    size = dist.get_world_size(group)
    if value.shape[0] == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    output = value.new_empty((size * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(output, value.contiguous(), group=group)
    output = output.reshape(size, *value.shape).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


# ===========================================================================
# Requests
# ===========================================================================

Mode = Literal["prefill", "decode"]


@dataclass
class ViduS3AvatarBackboneRequest:
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    audio_ref: Tensor | None = None
    speech_cond: Tensor | None = None
    resolution: tuple[int, int] = (720, 1280)
    duration: float = 0.0
    seed: int = 0
    cond_video_latent: Tensor | None = None
    references: tuple[Tensor, ...] = ()
    mode: Mode = "decode"
    cache_references: bool = False


@dataclass
class ViduS3EditingBackboneRequest:
    source_latent: Tensor
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    reference_latents: tuple[Tensor, ...] = ()
    seed: int = 0
    mode: Mode = "decode"


@dataclass
class ViduS3AvatarRefinerRequest:
    video_latent: Tensor
    audio_ref: Tensor | None = None
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3EditingRefinerRequest:
    video_latent: Tensor
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


# ===========================================================================
# Timeline
# ===========================================================================


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


def parse_prompt_timeline(
    prompt: str | list | dict,
    duration: float | None = None,
) -> list[PromptSegment]:
    """Parse a prompt timeline into chronological segments.

    Accepted shapes::

        [{"time_range": [0, 5], "Style": "...", ...}, ...]
        [{"start": 0, "end": 5, "prompt": "..."}, ...]
        [[0, 5, "..."], ...]
        {"start": 0, "end": 5, "prompt": "..."}
        "plain prompt"  ->  one segment covering ``duration``
    """
    data = load_prompt_data(prompt)
    return validate_prompt_segments(parse_prompt_data(data, duration), duration)


def load_prompt_data(prompt: str | list | dict):
    if not isinstance(prompt, str):
        return prompt
    text = prompt.strip()
    if not text.startswith(("[", "{")):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prompt is not valid timeline JSON") from exc


def parse_prompt_data(data, duration: float | None) -> list[PromptSegment]:
    if isinstance(data, str):
        return [PromptSegment(0.0, duration or 1.0, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [PromptSegment(0.0, duration or 1.0, json.dumps(data, ensure_ascii=False))]
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("prompt timeline must be a non-empty JSON list")

    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, text = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                text = item["prompt"] if set(item) == {"prompt"} else json.dumps(item, ensure_ascii=False)
            else:
                raise ValueError(f"prompt timeline item {index} needs start/end/prompt or time_range")
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, text = item
        else:
            raise ValueError(f"prompt timeline item {index} has unsupported shape")
        segments.append(PromptSegment(float(start), float(end), str(text)))
    return segments


def validate_prompt_segments(segments: list[PromptSegment], duration: float | None) -> list[PromptSegment]:
    previous_end = 0.0
    for index, segment in enumerate(segments):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            raise ValueError(f"prompt timeline item {index} has non-finite times")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(f"prompt timeline item {index} has invalid range [{segment.start}, {segment.end}]")
        if segment.start < previous_end - 1e-6:
            raise ValueError(f"prompt timeline item {index} overlaps the previous segment")
        if segment.start > previous_end + 1e-6:
            if duration is None or previous_end < duration:
                raise ValueError("Vidu S3 prompt timeline must cover the clip without gaps")
        elif segment.start != previous_end:
            if segment.end <= previous_end:
                raise ValueError(f"prompt timeline item {index} ends within the previous segment")
            segments[index] = PromptSegment(previous_end, segment.end, segment.prompt)
        previous_end = segment.end

    if duration is not None:
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        if segments[-1].end < duration:
            tail = segments[-1]
            segments[-1] = PromptSegment(tail.start, duration, tail.prompt)
        segments = [PromptSegment(s.start, min(s.end, duration), s.prompt) for s in segments if s.start < duration]
        if not segments:
            raise ValueError(f"prompt timeline has no segment within {duration}s")
    return segments


@dataclass(frozen=True)
class AvatarReferenceChange:
    """Scheduled Avatar reference image set taking effect at ``start`` seconds."""

    start: float
    images: tuple[Any, ...]


def frames_for_duration(duration: float, fps: int = 24) -> int:
    """Convert an Avatar duration in seconds (positive multiple of 0.5 s) to ``1 + 12*N`` frames."""
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration):
        raise ValueError("duration must be a finite positive number of seconds")
    if duration <= 0:
        raise ValueError("duration must be a finite positive number of seconds")
    frames = round(duration * fps)
    if abs(duration * 2 - round(duration * 2)) > 1e-6 or frames <= 0 or frames % (fps // 2):
        raise ValueError("duration must be a positive multiple of 0.5 s")
    return frames + 1


def parse_avatar_reference_timeline(
    timeline: str | Path | Sequence[dict[str, Any]],
    duration: float,
    *,
    base_dir: Path | None = None,
) -> tuple[AvatarReferenceChange, ...]:
    """Parse an Avatar reference timeline into ordered ``AvatarReferenceChange`` entries.

    Accepts:
      - A JSON file path (``Path`` or ``str``): relative image paths resolve
        against the JSON file's parent directory.
      - A JSON string representing a list of ``{"start": float, "images": [...]}`` dicts.
      - An in-memory list/tuple of ``{"start": float, "images": [...]}`` dicts whose
        ``images`` elements may be file paths (``str | Path``) or ``PIL.Image.Image``.
    """
    resolved_base = base_dir
    if isinstance(timeline, Path):
        resolved_base = timeline.parent
        items = json.loads(timeline.read_text(encoding="utf-8"))
    elif isinstance(timeline, str):
        stripped = timeline.strip()
        if stripped.startswith("["):
            try:
                items = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError("Avatar reference timeline is not valid JSON") from exc
        else:
            timeline_path = Path(stripped)
            if not timeline_path.is_file():
                raise ValueError(f"Avatar reference timeline file not found: {timeline_path}")
            resolved_base = timeline_path.parent
            items = json.loads(timeline_path.read_text(encoding="utf-8"))
    else:
        items = list(timeline)

    if not isinstance(items, list):
        raise ValueError("Avatar reference timeline must be a JSON array")

    changes: list[AvatarReferenceChange] = []
    previous_start = -1.0
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item.keys()) != {"start", "images"}:
            raise ValueError(f"Avatar reference timeline entry {index} needs start and images")
        start, images = item["start"], item["images"]
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or not math.isfinite(start)
            or start < 0
            or start <= previous_start
        ):
            raise ValueError(f"Avatar reference timeline entry {index} must have a nonnegative, increasing start time")
        if not isinstance(images, (list, tuple)) or len(images) > 3:
            raise ValueError(f"Avatar reference timeline entry {index} needs up to three images")

        resolved_images: list[Any] = []
        for image in images:
            if isinstance(image, Image.Image):
                resolved_images.append(image)
            elif isinstance(image, (str, Path)):
                raw = str(image)
                if not raw.strip():
                    raise ValueError(f"Avatar reference timeline entry {index} contains an empty image path")
                img_path = Path(raw)
                if not img_path.is_absolute() and resolved_base is not None:
                    img_path = resolved_base / img_path
                img_path = img_path.resolve()
                if start < duration and not img_path.is_file():
                    raise ValueError(f"Avatar reference image not found: {img_path}")
                resolved_images.append(str(img_path))
            else:
                raise ValueError(
                    f"Avatar reference timeline entry {index} contains unsupported image type {type(image).__name__}"
                )

        previous_start = float(start)
        if start < duration:
            changes.append(AvatarReferenceChange(float(start), tuple(resolved_images)))
    return tuple(changes)


def load_avatar_reference_timeline(path: str | Path, duration: float) -> tuple[AvatarReferenceChange, ...]:
    """Load and validate an Avatar reference timeline JSON file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Avatar reference timeline file not found: {file_path}")
    return parse_avatar_reference_timeline(file_path, duration)


# ===========================================================================
# Watermark
# ===========================================================================

_WATERMARK_TEXT = "AI-generated"


def watermark_frames(frames: torch.Tensor) -> torch.Tensor:
    """Stamp the mandatory "AI-generated" watermark on every frame.

    Called after VAE decode and before MP4 encoding.  The last decoded frame
    has already been consumed as refiner feedback, so stamping here does not
    affect generation quality.

    Args:
        frames: ``[1, 3, T, H, W]`` or ``[3, T, H, W]`` float32 in ``[-1, 1]``.

    Returns:
        Same shape in ``[-1, 1]`` with the watermark applied.
    """
    if frames.ndim == 4:
        frames = frames.unsqueeze(0)
    width, height = frames.size(-1), frames.size(-2)
    size = max(18, width // 32)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        font = ImageFont.load_default(size=size)
    left, top, right, bottom = font.getbbox(_WATERMARK_TEXT)
    mask = Image.new("L", (right - left + 1, bottom - top + 1))
    draw = ImageDraw.Draw(mask)
    draw.text((-left, -top), _WATERMARK_TEXT, font=font, fill=255)
    alpha = torch.from_numpy(np.array(mask)).to(device=frames.device, dtype=torch.float32).div_(255)
    # Blend in [0, 1] space, then return to [-1, 1].  The first step is
    # out-of-place: ``frames`` is an inference tensor from the decoder, and
    # in-place updates on those are forbidden outside inference mode.
    pixels = frames.mul(0.5).add(0.5).clamp(0, 1)
    h, w = min(alpha.shape[0], height - 1), min(alpha.shape[1], width - 1)
    alpha = alpha[:h, :w]
    y, x = max(0, height - h - 10), max(0, width - w - 10)
    region = pixels[..., y : y + h, x : x + w]
    shadow = pixels[..., y + 1 : y + h + 1, x + 1 : x + w + 1]
    blend = alpha.to(pixels.dtype)
    shadow.mul_(1 - blend * 0.10)
    region.lerp_(torch.ones_like(alpha, dtype=pixels.dtype), blend * 0.15)
    return pixels.mul_(2.0).sub_(1.0)
