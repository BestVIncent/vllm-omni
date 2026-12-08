# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase 0 CPU unit tests for Vidu S3 Avatar reference timeline, audio I/O, and backbone options."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.vidu_s3.conditioning import (
    load_avatar_audio,
    load_avatar_reference,
)
from vllm_omni.diffusion.models.vidu_s3.layers import (
    renoise_avatar_head,
    validate_attention_backend,
    validate_i0_renoise_t,
    vidu_s3_attention,
)
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import (
    ViduS3Pipeline,
    build_payload,
)
from vllm_omni.diffusion.models.vidu_s3.utils import (
    frames_for_duration,
    load_avatar_reference_timeline,
    parse_avatar_reference_timeline,
)
from vllm_omni.diffusion.models.vidu_s3.weights import validate_export
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_image(path: Path, size: tuple[int, int] = (64, 64), mode: str = "RGB", color=(120, 80, 200)) -> Path:
    img = Image.new(mode, size, color=color)
    img.save(path)
    return path


def _make_wav(path: Path, duration_s: float = 2.0, sr: int = 16_000, freq_hz: float = 440.0) -> Path:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    wave = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    sf.write(str(path), wave, sr, subtype="PCM_16")
    return path


def _make_mp4_audio_only(path: Path, duration_s: float = 1.5, sr: int = 44_100) -> Path:
    import av

    container = av.open(str(path), mode="w", format="mp4")
    stream = container.add_stream("aac", rate=sr)
    stream.layout = "mono"
    n_samples = int(duration_s * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr
    samples = (0.2 * np.sin(2.0 * math.pi * 330.0 * t))[None, :]
    frame_size = 1024
    for offset in range(0, n_samples, frame_size):
        chunk = samples[:, offset : offset + frame_size]
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
        frame.sample_rate = sr
        frame.pts = offset
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    return path


def _make_snapshot(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    index = {
        "_class_name": "ViduS3Pipeline",
        "models": {
            "avatar-mini": {"task": "avatar", "variant": "mini", "subfolder": "avatar-mini"},
            "avatar-pro": {"task": "avatar", "variant": "pro", "subfolder": "avatar-pro"},
            "editing-mini": {"task": "editing", "variant": "mini", "subfolder": "editing-mini"},
            "editing-pro": {"task": "editing", "variant": "pro", "subfolder": "editing-pro"},
        },
    }
    (root / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    return root


def test_parse_and_load_avatar_reference_timeline_file_and_relative_paths(tmp_path):
    img1 = _make_image(tmp_path / "fan.png", (64, 64))
    img2 = _make_image(tmp_path / "cup.png", (48, 64))
    timeline_file = tmp_path / "refs.json"
    timeline_file.write_text(
        json.dumps(
            [
                {"start": 0.0, "images": ["fan.png"]},
                {"start": 1.0, "images": ["fan.png", "cup.png"]},
                {"start": 1.5, "images": []},
                {"start": 5.0, "images": ["missing_after_duration.png"]},
            ]
        ),
        encoding="utf-8",
    )

    changes = load_avatar_reference_timeline(timeline_file, duration=2.0)
    assert len(changes) == 3
    assert changes[0].start == 0.0
    assert changes[0].images == (str(img1.resolve()),)
    assert changes[1].start == 1.0
    assert changes[1].images == (str(img1.resolve()), str(img2.resolve()))
    assert changes[2].start == 1.5
    assert changes[2].images == ()


@pytest.mark.parametrize(
    ("bad_items", "match"),
    [
        ([{"start": -0.5, "images": []}], "nonnegative, increasing"),
        ([{"start": 1.0, "images": []}, {"start": 1.0, "images": []}], "nonnegative, increasing"),
        ([{"start": 1.0, "images": []}, {"start": 0.5, "images": []}], "nonnegative, increasing"),
        ([{"start": 0.0, "images": ["a.png", "b.png", "c.png", "d.png"]}], "up to three"),
        ([{"start": 0.0}], "needs start and images"),
        ([{"start": 0.0, "images": ["   "]}], "empty image path"),
    ],
)
def test_parse_avatar_reference_timeline_rejects_invalid_entries(bad_items, match):
    with pytest.raises(ValueError, match=match):
        parse_avatar_reference_timeline(bad_items, duration=3.0)


def test_parse_avatar_reference_timeline_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        parse_avatar_reference_timeline([{"start": 0.0, "images": [str(tmp_path / "nope.png")]}], duration=2.0)


def test_load_avatar_reference_rgba_composite_and_aspect_guard(tmp_path):
    rgba = _make_image(tmp_path / "transparent.png", (64, 64), mode="RGBA", color=(0, 0, 0, 0))
    tensor = load_avatar_reference(rgba, side=64.0)
    assert tensor.shape == (1, 3, 1, 64, 64)
    # Fully transparent pixels composited onto white map to +1.0 in [-1, 1].
    assert torch.allclose(tensor, torch.ones_like(tensor), atol=1e-4)

    # Extreme aspect ratio whose 16-pixel-rounded area exceeds 2 * side^2 is rejected.
    wide = _make_image(tmp_path / "extreme.png", (2048, 16))
    with pytest.raises(ValueError, match="aspect ratio cannot fit"):
        load_avatar_reference(wide, side=32.0)


def test_load_avatar_audio_wav_sinc_and_pyav_aac_fallback(tmp_path):
    wav_path = _make_wav(tmp_path / "speech_16k.wav", duration_s=1.0, sr=16_000)
    wave_wav = load_avatar_audio(wav_path)
    assert wave_wav.shape == (1, 2, 48_000)
    assert wave_wav.dtype == torch.float32
    assert torch.allclose(wave_wav[:, 0], wave_wav[:, 1])

    # In-memory tuple resampling
    mono_24k = np.zeros(24_000, dtype=np.float32)
    wave_mem = load_avatar_audio((mono_24k, 24_000))
    assert wave_mem.shape == (1, 2, 48_000)

    # PyAV container fallback (AAC inside MP4, unsupported by libsndfile)
    aac_mp4 = _make_mp4_audio_only(tmp_path / "speech.m4a", duration_s=1.2, sr=44_100)
    wave_aac = load_avatar_audio(aac_mp4)
    assert wave_aac.ndim == 3 and wave_aac.shape[0] == 1 and wave_aac.shape[1] == 2
    assert wave_aac.shape[-1] >= 48_000


def test_frames_for_duration_and_renoise_and_attention_helpers():
    assert frames_for_duration(1.0) == 25
    assert frames_for_duration(2.5) == 61
    with pytest.raises(ValueError, match="0.5 s"):
        frames_for_duration(1.3)
    with pytest.raises(ValueError, match="finite positive"):
        frames_for_duration(0.0)

    assert validate_i0_renoise_t(None) == 0.0
    assert validate_i0_renoise_t(0.25) == 0.25
    with pytest.raises(ValueError, match="i0_renoise_t"):
        validate_i0_renoise_t(1.5)
    with pytest.raises(ValueError, match="i0_renoise_t"):
        validate_i0_renoise_t(True)

    tokens = torch.ones((4, 8), dtype=torch.bfloat16)
    r1 = renoise_avatar_head(tokens, 0.25, seed=7)
    r2 = renoise_avatar_head(tokens, 0.25, seed=7)
    assert torch.equal(r1, r2)
    assert r1.dtype == torch.bfloat16
    assert not torch.equal(r1, tokens)

    assert validate_attention_backend(None) == "auto"
    assert validate_attention_backend("SDPA") == "sdpa"
    with pytest.raises(ValueError, match="attention_backend"):
        validate_attention_backend("unknown_backend")

    q = torch.randn(1, 6, 2, 16)
    k = torch.randn(1, 6, 2, 16)
    v = torch.randn(1, 6, 2, 16)
    out_auto = vidu_s3_attention(q, k, v, backend="auto", layout="bthd")
    out_sdpa = vidu_s3_attention(q, k, v, backend="sdpa", layout="bthd")
    assert out_auto.shape == q.shape
    assert torch.allclose(out_auto, out_sdpa)
    with pytest.raises(ValueError, match="CUDA"):
        vidu_s3_attention(q, k, v, backend="sage", layout="bthd")


def test_validate_export_supports_bf16_override(tmp_path):
    export_dir = tmp_path / "bf16"
    export_dir.mkdir()
    (export_dir / "model.safetensors").write_bytes(b"stub")
    (export_dir / "config.json").write_text(json.dumps({"task": "avatar", "gemm_backend": "bf16"}), encoding="utf-8")
    (export_dir / "export_manifest.json").write_text(
        json.dumps({"task": "avatar", "kind": "mini", "precision": "bf16", "shards": ["model.safetensors"]}),
        encoding="utf-8",
    )
    validate_export(export_dir, "avatar", "mini", gemm_backend="bf16")
    with pytest.raises(ValueError, match="expected avatar mini int8"):
        validate_export(export_dir, "avatar", "mini")


def test_build_payload_avatar_reference_timeline_and_duration(tmp_path):
    portrait = _make_image(tmp_path / "portrait.png", (64, 64))
    audio = _make_wav(tmp_path / "speech.wav", duration_s=2.0)
    ref1 = _make_image(tmp_path / "ref1.png", (64, 64))
    ref2 = _make_image(tmp_path / "ref2.png", (64, 64))

    sp = OmniDiffusionSamplingParams()
    sp.extra_args = {
        "image_path": str(portrait),
        "audio_path": str(audio),
        "duration": 2.0,
        "reference_timeline": [
            {"start": 0.0, "images": [str(ref1)]},
            {"start": 1.0, "images": [str(ref1), str(ref2)]},
            {"start": 1.5, "images": []},
        ],
    }
    req = SimpleNamespace(prompts=["the host greets the audience"], sampling_params=sp)
    payload = build_payload(req, "avatar")
    assert payload["num_frames"] == 49
    # ref1 is deduplicated across entries 0 and 1.
    assert len(payload["avatar_reference_sources"]) == 2
    assert payload["avatar_reference_timeline"] == [
        {"start": 0.0, "image_indices": (0,)},
        {"start": 1.0, "image_indices": (0, 1)},
        {"start": 1.5, "image_indices": ()},
    ]

    # Combining both reference_timeline and reference_image_paths is rejected.
    sp.extra_args["reference_image_paths"] = [str(ref1)]
    with pytest.raises(OmniClientError, match="not both"):
        build_payload(req, "avatar")


def test_avatar_run_passes_reference_timeline_and_preserves_cache_identity(tmp_path, monkeypatch):
    root = _make_snapshot(tmp_path / "snapshot")
    portrait = _make_image(tmp_path / "portrait.png", (64, 64))
    audio = _make_wav(tmp_path / "speech.wav", duration_s=2.0, sr=16_000)
    ref1 = _make_image(tmp_path / "fan.png", (64, 64))
    ref2 = _make_image(tmp_path / "cup.png", (64, 64))

    od_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        task_type="avatar",
        enforce_eager=True,
        model_config={"model_variant": "avatar-mini", "text_encoder_device": "cpu", "max_num_frames": 2000},
    )
    pipe = ViduS3Pipeline(od_config=od_config)
    pipe.device = torch.device("cpu")

    encoded_calls: list[tuple[int, ...]] = []

    class FakeVAE:
        def encode(self, pixels: torch.Tensor, image: bool = False) -> torch.Tensor:
            encoded_calls.append(tuple(pixels.shape))
            _, _, t, h, w = pixels.shape
            return torch.full((1, 48, t, max(1, h // 16), max(1, w // 16)), float(len(encoded_calls)))

        def decode_chunk(self, z: torch.Tensor) -> torch.Tensor:
            _, _, t, h, w = z.shape
            frames = 1 + 4 * (t - 1) if t == 4 else 4 * t
            return torch.zeros((1, 3, frames, h * 16, w * 16), dtype=torch.float32)

    recorded_requests = []

    class FakeBackbone:
        def reset(self) -> None:
            pass

        def infer(self, req):
            recorded_requests.append(req)
            h = req.resolution[0] // 16
            w = req.resolution[1] // 16
            t = 1 if req.mode == "prefill" else 3
            return torch.zeros((1, 48, t, h, w))

    class FakeRefiner:
        def infer(self, req):
            _, c, t, h, w = req.video_latent.shape
            return torch.zeros((1, c, t, h * 2, w * 2))

    monkeypatch.setattr(pipe, "load_vae", lambda: FakeVAE())
    monkeypatch.setattr(pipe, "load_backbone", lambda: FakeBackbone())
    monkeypatch.setattr(pipe, "load_refiner", lambda: FakeRefiner())
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.encode_prompts",
        lambda _tok, _te, prompts: (
            [torch.zeros((1, 4, 16)) for _ in prompts],
            [torch.ones((1, 4), dtype=torch.long) for _ in prompts],
        ),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.build_avatar_audio",
        lambda wave, duration, _av, _se, device: torch.zeros((1, 832, 8 + 25 * round(duration * 2))),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.encode_mp4",
        lambda video, fps=24, audio=None, audio_sample_rate=None: b"FAKE_MP4",
    )

    sp = OmniDiffusionSamplingParams(num_frames=49, seed=7)
    sp.extra_args = {
        "image_path": str(portrait),
        "audio_path": str(audio),
        "backbone_resolution": "384",
        "reference_timeline": [
            {"start": 0.0, "images": [str(ref1)]},
            {"start": 1.0, "images": [str(ref1), str(ref2)]},
            {"start": 1.5, "images": []},
        ],
    }
    req = SimpleNamespace(
        prompts=[
            json.dumps(
                [
                    {"start": 0.0, "end": 1.0, "prompt": "hold fan"},
                    {"start": 1.0, "end": 2.0, "prompt": "show cup"},
                ]
            )
        ],
        sampling_params=sp,
    )
    payload = build_payload(req, "avatar", max_num_frames=pipe.max_num_frames)
    group = SimpleNamespace(world_size=1, rank=0, rank_in_group=0)
    mp4_bytes, sr = pipe.run(payload, group)

    assert mp4_bytes == b"FAKE_MP4"
    assert sr == 48_000
    # 2.0s -> 1 prefill + 4 body chunks = 5 backbone calls
    assert len(recorded_requests) == 5
    assert all(r.cache_references is True for r in recorded_requests)
    # Chunk 0 (t=0.0, prefill), Chunk 1 (t=0.0), Chunk 2 (t=0.5): [ref1] with same tuple identity!
    assert len(recorded_requests[0].references) == 1
    assert recorded_requests[1].references is recorded_requests[0].references
    assert recorded_requests[2].references is recorded_requests[0].references
    # Chunk 3 (t=1.0): [ref1, ref2]
    assert len(recorded_requests[3].references) == 2
    assert recorded_requests[3].references[0] is recorded_requests[0].references[0]
    # Chunk 4 (t=1.5): cleared []
    assert recorded_requests[4].references == ()
