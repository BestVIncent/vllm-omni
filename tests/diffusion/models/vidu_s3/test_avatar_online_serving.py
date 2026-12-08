# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase 1 CPU unit tests for Vidu S3 Avatar multimodal contract, OpenAI serving, and resident mode."""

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
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import (
    ViduS3Pipeline,
    build_payload,
    vidu_s3_post_process,
)
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video import (
    OmniOpenAIServingVideo,
    ReferenceAudio,
    ReferenceImage,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import (
    get_extra_body_params,
    get_video_generation_defaults,
    should_preserve_reference_image_size,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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


def _make_wav(path: Path, duration_s: float = 1.5, sr: int = 16_000) -> Path:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    sf.write(str(path), 0.1 * np.sin(2.0 * math.pi * 440.0 * t), sr, subtype="PCM_16")
    return path


def test_vidu_s3_metadata_and_model_extras():
    meta = get_diffusion_model_metadata("ViduS3Pipeline")
    assert meta is not None
    assert meta.final_output_type == "video"
    assert meta.supports_multimodal_inputs is True
    assert meta.max_multimodal_image_inputs == 4
    assert meta.supports_mixed_reference_inputs is True
    assert meta.supports_timeline_guides is True

    assert should_preserve_reference_image_size("ViduS3Pipeline", model=None) is True
    defaults = get_video_generation_defaults("ViduS3Pipeline")
    assert defaults is not None
    assert defaults.fps == 24.0
    assert defaults.num_frames == 25
    extras = get_extra_body_params("ViduS3Pipeline")
    assert {"backbone_resolution", "duration", "reference_timeline", "image_path", "audio_path"} <= extras


def test_build_payload_accepts_multimodal_pil_audio_and_timeline_guides(tmp_path):
    portrait = Image.new("RGB", (96, 128), color=(100, 120, 140))
    ref1 = Image.new("RGB", (64, 64), color=(200, 10, 10))
    ref2 = Image.new("RGB", (64, 64), color=(10, 200, 10))
    audio_wave = (np.zeros(24_000, dtype=np.float32), 16_000)

    # Case 1: multi-image list [portrait, ref1, ref2] + in-memory waveform tuple
    req = SimpleNamespace(
        prompts=[
            {
                "prompt": "the speaker smiles",
                "multi_modal_data": {
                    "image": [portrait, ref1, ref2],
                    "audio": audio_wave,
                },
            }
        ],
        sampling_params=OmniDiffusionSamplingParams(num_frames=25),
    )
    payload = build_payload(req, "avatar")
    assert payload["image_data"] is not None
    assert payload["image_path"] is None
    assert payload["aspect"] == pytest.approx(96 / 128)
    assert payload["audio_data"] is audio_wave
    assert len(payload["avatar_reference_sources"]) == 2
    assert payload["avatar_reference_timeline"] == [{"start": 0.0, "image_indices": (0, 1)}]

    # Case 2: timeline_guides with frame_index -> seconds
    req_guides = SimpleNamespace(
        prompts=[
            {
                "prompt": "the speaker picks up props",
                "multi_modal_data": {
                    "image": portrait,
                    "audio": audio_wave,
                    "timeline_guides": [
                        {"frame_index": 0, "image": ref1},
                        {"frame_index": 24, "image": ref2},
                    ],
                },
            }
        ],
        sampling_params=OmniDiffusionSamplingParams(num_frames=49),
    )
    payload_guides = build_payload(req_guides, "avatar")
    assert payload_guides["avatar_reference_timeline"] == [
        {"start": 0.0, "image_indices": (0,)},
        {"start": 1.0, "image_indices": (1,)},
    ]

    # Invalid timeline_guides (negative frame_index or video guide)
    bad_req = SimpleNamespace(
        prompts=[
            {
                "prompt": "bad guide",
                "multi_modal_data": {
                    "image": portrait,
                    "audio": audio_wave,
                    "timeline_guides": [{"frame_index": -1, "image": ref1}],
                },
            }
        ],
        sampling_params=OmniDiffusionSamplingParams(num_frames=25),
    )
    with pytest.raises(OmniClientError, match="nonnegative integer"):
        build_payload(bad_req, "avatar")


def test_resident_mode_reuses_models_across_requests(tmp_path, monkeypatch):
    root = _make_snapshot(tmp_path / "snapshot")
    wav_path = _make_wav(tmp_path / "speech.wav", duration_s=1.5)
    portrait = Image.new("RGB", (64, 64), color=(80, 90, 100))

    od_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        task_type="avatar",
        enforce_eager=True,
        model_config={
            "model_variant": "avatar-mini",
            "text_encoder_device": "cpu",
            "resident_mode": "resident",
        },
    )
    pipe = ViduS3Pipeline(od_config=od_config)
    pipe.device = torch.device("cpu")
    assert pipe.resident is True

    counts = {"vae_load": 0, "vae_reset": 0, "backbone_load": 0, "backbone_reset": 0, "refiner_load": 0}

    class FakeVAE:
        def reset_decode_cache(self) -> None:
            counts["vae_reset"] += 1

        def encode(self, pixels: torch.Tensor, image: bool = False) -> torch.Tensor:
            _, _, t, h, w = pixels.shape
            return torch.zeros((1, 48, t, max(1, h // 16), max(1, w // 16)))

        def decode_chunk(self, z: torch.Tensor) -> torch.Tensor:
            _, _, t, h, w = z.shape
            frames = 1 + 4 * (t - 1) if t == 4 else 4 * t
            return torch.zeros((1, 3, frames, h * 16, w * 16), dtype=torch.float32)

    class FakeBackbone:
        def reset(self) -> None:
            counts["backbone_reset"] += 1

        def infer(self, req):
            h = req.resolution[0] // 16
            w = req.resolution[1] // 16
            t = 1 if req.mode == "prefill" else 3
            return torch.zeros((1, 48, t, h, w))

    class FakeRefiner:
        def infer(self, req):
            _, c, t, h, w = req.video_latent.shape
            return torch.zeros((1, c, t, h * 2, w * 2))

    def load_vae():
        counts["vae_load"] += 1
        return FakeVAE()

    def load_backbone():
        counts["backbone_load"] += 1
        return FakeBackbone()

    def load_refiner():
        counts["refiner_load"] += 1
        return FakeRefiner()

    monkeypatch.setattr(pipe, "load_vae", load_vae)
    monkeypatch.setattr(pipe, "load_backbone", load_backbone)
    monkeypatch.setattr(pipe, "load_refiner", load_refiner)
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
        lambda video, fps=24, audio=None, audio_sample_rate=None: b"RESIDENT_MP4",
    )

    req = SimpleNamespace(
        prompts=[
            {
                "prompt": "hello",
                "multi_modal_data": {"image": portrait, "audio": str(wav_path)},
            }
        ],
        sampling_params=OmniDiffusionSamplingParams(num_frames=25, extra_args={"backbone_resolution": "384"}),
    )
    payload = build_payload(req, "avatar")
    group = SimpleNamespace(world_size=1, rank=0, rank_in_group=0)

    # Two consecutive requests should load each video component only once.
    out1 = pipe.run(payload, group)
    out2 = pipe.run(payload, group)
    assert out1 == (b"RESIDENT_MP4", 48_000)
    assert out2 == (b"RESIDENT_MP4", 48_000)
    assert counts["vae_load"] == 1
    assert counts["backbone_load"] == 1
    assert counts["refiner_load"] == 1
    assert counts["vae_reset"] >= 2
    assert counts["backbone_reset"] >= 2


def test_invalid_resident_mode_rejected(tmp_path):
    root = _make_snapshot(tmp_path / "snapshot")
    od_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        task_type="avatar",
        enforce_eager=True,
        model_config={"model_variant": "avatar-mini", "resident_mode": "invalid"},
    )
    with pytest.raises(ValueError, match="resident_mode"):
        ViduS3Pipeline(od_config=od_config)


@pytest.mark.asyncio
async def test_openai_serving_video_forwards_avatar_multimodal_and_passthrough_mp4(tmp_path, monkeypatch):
    root = _make_snapshot(tmp_path / "snapshot")
    wav_path = _make_wav(tmp_path / "speech.wav", duration_s=1.0)
    portrait = Image.new("RGB", (96, 128), color=(40, 80, 120))
    captured: dict = {}

    class FakeAsyncOmni:
        def __init__(self):
            self.od_config = SimpleNamespace(model_class_name="ViduS3Pipeline", model=str(root))
            self.stage_configs = [
                SimpleNamespace(
                    stage_type="diffusion",
                    model_arch="ViduS3Pipeline",
                    final_output=True,
                    final_output_type="video",
                    engine_args=SimpleNamespace(model_class_name="ViduS3Pipeline", model=str(root)),
                )
            ]
            self.default_sampling_params_list = [OmniDiffusionSamplingParams()]

        async def generate(self, prompt, request_id, sampling_params_list, output_modalities=None):
            captured["prompt"] = prompt
            captured["sampling_params"] = sampling_params_list[0]
            payload = vidu_s3_post_process((b"PREENCODED_VIDU_MP4", 48_000))
            yield SimpleNamespace(
                images=payload["video"],
                multimodal_output=payload,
                stage_durations={"diffusion": 0.1},
                peak_memory_mb=128.0,
                metrics=None,
            )

    monkeypatch.setattr(
        "vllm_omni.entrypoints.openai.serving_video.count_mp4_frames",
        lambda data: 25 if data == b"PREENCODED_VIDU_MP4" else 0,
    )
    engine = FakeAsyncOmni()
    handler = OmniOpenAIServingVideo(engine, model_name=str(root), stage_configs=engine.stage_configs)
    assert handler.preserves_reference_image_size is True
    assert handler.supports_mixed_reference_inputs is True
    assert handler.supports_timeline_guides is True

    request = VideoGenerationRequest(
        prompt="the presenter smiles warmly",
        num_frames=25,
        fps=24,
        extra_params={"backbone_resolution": "384"},
    )
    encoded = await handler.generate_video_bytes(
        request,
        reference_id="vid_test_1",
        reference_image=ReferenceImage(data=portrait),
        reference_audio=ReferenceAudio(path=str(wav_path)),
    )
    assert encoded.video_bytes == b"PREENCODED_VIDU_MP4"
    assert encoded.video_metadata["fps"] == 24.0
    assert encoded.video_metadata["num_frames"] == 25
    # Verify portrait kept its original 96x128 size (not forcibly resized to 512x512).
    mm = captured["prompt"]["multi_modal_data"]
    assert mm["image"].size == (96, 128)
    assert mm["audio"] == str(wav_path)
    # Verify build_payload accepts the exact prompt + sampling_params built by serving_video.py.
    payload = build_payload(
        SimpleNamespace(prompts=[captured["prompt"]], sampling_params=captured["sampling_params"]),
        "avatar",
    )
    assert payload["aspect"] == pytest.approx(96 / 128)
    assert payload["audio_path"] == str(wav_path.resolve())
    assert payload["resolution"] == "384"
