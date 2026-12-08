# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase 2 tests for Vidu S3 Avatar real-time streaming, interactions, and 2-stage disagg."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybase64
import pytest
import soundfile as sf
import torch
import yaml
from PIL import Image
from torch import nn

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
from vllm_omni.diffusion.interaction.registry import STRUCTURED_HANDLER_REGISTRY
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.interface import supports_interaction_apply, supports_step_execution
from vllm_omni.diffusion.models.vidu_s3.conditioning import CHUNK_SAMPLES, build_avatar_audio
from vllm_omni.diffusion.models.vidu_s3.interaction import VIDU_S3_STREAM_STATE_KEY
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline, vidu_s3_post_process
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3_disagg import (
    ViduS3AvatarBackbonePipeline,
    ViduS3AvatarRefinerPipeline,
    ViduS3BackboneChunkPayload,
)
from vllm_omni.diffusion.models.vidu_s3.streaming import (
    MUX_LEAD_SAMPLES,
    AsyncPromptUpdater,
    StreamingAudioBuffer,
    StreamingAvatarAudioEncoder,
    pcm16_bytes_to_stereo_48k,
)
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS, _DIFFUSION_POST_PROCESS_FUNCS
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.entrypoints.openai.protocol.videos import AudioReference, VideoGenerationRequest
from vllm_omni.entrypoints.openai.serving_video_output_stream import (
    _MAX_CONTROL_MESSAGE_SIZE,
    OmniStreamingVideoOutputHandler,
)
from vllm_omni.entrypoints.openai.video_api_utils import FragmentedMP4VideoEncoder
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.capability import DIFFUSION_MERGED_LORA_REGISTRY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_snapshot(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    models = {
        f"{task}-{variant}": {"task": task, "variant": variant, "subfolder": f"{task}-{variant}"}
        for task in ("avatar", "editing")
        for variant in ("mini", "pro")
    }
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "ViduS3Pipeline", "models": models}),
        encoding="utf-8",
    )
    return root


def _make_config(
    root: Path,
    variant: str = "avatar-mini",
    *,
    step_execution: bool = True,
    streaming_output: bool = True,
    parallel: DiffusionParallelConfig | None = None,
) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(
        model=str(root),
        model_class_name="ViduS3Pipeline",
        dtype=torch.bfloat16,
        enforce_eager=True,
        step_execution=step_execution,
        streaming_output=streaming_output,
        parallel_config=parallel or DiffusionParallelConfig(),
        model_config={"model_variant": variant, "resident_mode": "resident"},
    )


def _image_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = pybase64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _wav_to_data_uri(seconds: float = 1.0, sample_rate: int = 24_000) -> str:
    t = np.linspace(0.0, seconds, int(round(seconds * sample_rate)), endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    b64 = pybase64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


class _DeterministicDac(nn.Module):
    """Deterministic fake DAC matching the 48 kHz / 960 stride grid."""

    downsampling_ratio = 960

    def encode(self, wave: torch.Tensor) -> torch.Tensor:
        # [B, 2, T] -> [B, 64, T // 960] using causal block mean + channel pattern.
        n_tok = wave.shape[-1] // self.downsampling_ratio
        trimmed = wave[..., -n_tok * self.downsampling_ratio :]
        blocks = trimmed.view(wave.shape[0], 2, n_tok, self.downsampling_ratio).mean(dim=-1)
        ch = blocks.mean(dim=1, keepdim=True)  # [B, 1, n_tok]
        scale = torch.linspace(0.5, 1.5, 64, dtype=wave.dtype).view(1, 64, 1)
        return (ch * scale).contiguous()


class _DeterministicSpeech(nn.Module):
    """Deterministic fake Wav2Vec2 producing 50 Hz [B, T_tok, 768] features."""

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        n_tok = wave.shape[-1] // 960
        trimmed = wave[..., -n_tok * 960 :]
        blocks = trimmed.view(wave.shape[0], 2, n_tok, 960).mean(dim=(1, 3))  # [B, n_tok]
        scale = torch.linspace(0.25, 1.0, 768, dtype=wave.dtype).view(1, 1, 768)
        return (blocks.unsqueeze(-1) * scale).contiguous()


class _FakeTextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.seen_prompts: list[str] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        val = input_ids.float().unsqueeze(-1).expand(bsz, seq_len, 16)
        return val


class _FakeTokenizer:
    def __call__(self, prompts, padding=False, truncation=True, max_length=4096, return_tensors="pt"):
        del padding, truncation, max_length, return_tensors
        # Encode deterministic token ids derived from prompt characters.
        rows = []
        for p in prompts:
            ids = [max(1, (ord(ch) % 97) + 1) for ch in p[:6]] or [1]
            rows.append(ids)
        max_len = max(len(r) for r in rows)
        input_ids = torch.zeros((len(rows), max_len), dtype=torch.long)
        mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


class _FakeBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def infer(self, req) -> torch.Tensor:
        self.calls.append(
            {
                "mode": req.mode,
                "has_prompt": req.prompt is not None,
                "num_refs": len(req.references),
                "refs_id": id(req.references),
                "audio_tokens": int(req.audio_ref.shape[-1]),
            }
        )
        h_l = req.resolution[0] // 16
        w_l = req.resolution[1] // 16
        t_len = 1 if req.mode == "prefill" else 3
        return torch.full((1, 48, t_len, h_l, w_l), float(len(self.calls)), dtype=torch.float32)


class _FakeRefiner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def infer(self, req) -> torch.Tensor:
        self.calls.append(
            {
                "latent_start": req.latent_start,
                "t_len": int(req.video_latent.shape[2]),
                "has_ref": req.reference_latent is not None,
                "ref_mean": float(req.reference_latent.mean()) if req.reference_latent is not None else None,
            }
        )
        b, c, t, h, w = req.video_latent.shape
        return torch.zeros((b, c, t, h * 2, w * 2), dtype=torch.float32)


class _FakeVideoCodec:
    def __init__(self) -> None:
        self.encode_calls: list[torch.Tensor] = []
        self.decode_cache_resets = 0

    def reset_decode_cache(self) -> None:
        self.decode_cache_resets += 1

    def encode(self, x: torch.Tensor, *, image: bool = False) -> torch.Tensor:
        del image
        self.encode_calls.append(x.detach().cpu().clone())
        # Spatial stride 16 on small fake tensors -> latent [1, 48, 1, H//16, W//16]
        h_l = max(1, x.shape[-2] // 16)
        w_l = max(1, x.shape[-1] // 16)
        return torch.full((1, 48, 1, h_l, w_l), float(x.mean()), dtype=torch.float32)

    def decode_chunk(self, z: torch.Tensor) -> torch.Tensor:
        t = int(z.shape[2])
        num_frames = 13 if t == 4 else 12
        # Emit uniform neutral gray frames (value 0.0) so we can verify rolling HR ref
        # is encoded BEFORE watermark_frames() stamps the bottom-right corner.
        return torch.zeros((1, 3, num_frames, 64, 64), dtype=torch.float32)


def _wire_fake_streaming_pipeline(root: Path, monkeypatch: pytest.MonkeyPatch) -> ViduS3Pipeline:
    cfg = _make_config(root, "avatar-mini", step_execution=True, streaming_output=True)
    pipe = ViduS3Pipeline(od_config=cfg)
    pipe.loaded = True
    pipe.tokenizer = _FakeTokenizer()
    pipe.text_encoder = _FakeTextEncoder()
    pipe.audio_vae = _DeterministicDac()
    pipe.speech_encoder = _DeterministicSpeech()
    pipe.vae = _FakeVideoCodec()
    pipe.backbone = _FakeBackbone()
    pipe.refiner = _FakeRefiner()
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.get_world_group",
        lambda: SimpleNamespace(world_size=1, rank=0, rank_in_group=0, device_group=None),
    )
    return pipe


# ---------------------------------------------------------------------------
# 1. Audio buffer & incremental encoder tests
# ---------------------------------------------------------------------------


def test_pcm16_decode_and_streaming_audio_buffer():
    # 0.75 s of 24 kHz mono PCM16 -> 36 000 samples at 48 kHz stereo.
    n_samples_24k = 18_000
    pcm = (np.ones(n_samples_24k, dtype=np.int16) * 8192).tobytes()
    stereo = pcm16_bytes_to_stereo_48k(pcm, sample_rate=24_000, channels=1)
    assert stereo.shape == (1, 2, 36_000)
    assert torch.allclose(stereo[:, 0], stereo[:, 1])

    buf = StreamingAudioBuffer()
    # Idle live mode yields 0.5 s silence when empty & unfinished.
    idle = buf.pop_chunk(pad_silence_if_empty=True)
    assert idle is not None and idle.shape == (1, 2, CHUNK_SAMPLES)
    assert float(idle.abs().max()) == 0.0

    buf.append_pcm16(pcm, sample_rate=24_000, channels=1)
    assert buf.buffered_samples == 36_000

    first = buf.pop_chunk(pad_silence_if_empty=False)
    assert first is not None and first.shape == (1, 2, CHUNK_SAMPLES)
    assert buf.buffered_samples == 12_000
    # Partial remainder waits when pad_silence_if_empty=False and not finished.
    assert buf.pop_chunk(pad_silence_if_empty=False) is None

    # interrupt() drops queued remainder immediately.
    assert buf.interrupt() == 12_000
    assert buf.buffered_samples == 0

    # mark_finished() zero-pads partial tail and returns None afterward.
    buf.append_waveform(torch.full((1, 2, 10_000), 0.5))
    buf.mark_finished()
    tail = buf.pop_chunk(pad_silence_if_empty=True)
    assert tail is not None and tail.shape == (1, 2, CHUNK_SAMPLES)
    assert torch.allclose(tail[..., :10_000], torch.full((1, 2, 10_000), 0.5))
    assert float(tail[..., 10_000:].abs().max()) == 0.0
    assert buf.pop_chunk(pad_silence_if_empty=True) is None


def test_streaming_audio_encoder_matches_offline_build_avatar_audio():
    dac = _DeterministicDac()
    speech = _DeterministicSpeech()
    t = torch.linspace(0.0, 1.0, 48_000, dtype=torch.float32)
    wave = torch.stack((torch.sin(2.0 * np.pi * 220.0 * t), torch.cos(2.0 * np.pi * 330.0 * t)), dim=0).unsqueeze(0)

    offline = build_avatar_audio(wave, 1.0, dac, speech, device=torch.device("cpu"))
    assert offline.shape == (1, 64 + 768, 8 + 25 * 2)

    stream_enc = StreamingAvatarAudioEncoder(dac, speech, device=torch.device("cpu"))
    h_dac, h_speech = stream_enc.encode_head()
    c0_dac, c0_speech = stream_enc.encode_body_chunk(wave[..., :CHUNK_SAMPLES])
    c1_dac, c1_speech = stream_enc.encode_body_chunk(wave[..., CHUNK_SAMPLES : 2 * CHUNK_SAMPLES])

    stream_dac = torch.cat((h_dac, c0_dac, c1_dac), dim=-1)
    stream_speech = torch.cat((h_speech, c0_speech, c1_speech), dim=-1)
    stream_full = torch.cat((stream_dac, stream_speech), dim=1)
    assert torch.allclose(stream_full, offline, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. AsyncPromptUpdater tests
# ---------------------------------------------------------------------------


def test_async_prompt_updater_caches_and_coalesces():
    encode_calls: list[str] = []

    def fake_encode(text: str):
        encode_calls.append(text)
        return torch.full((1, 4, 8), float(len(text))), torch.ones((1, 4), dtype=torch.long)

    updater = AsyncPromptUpdater(fake_encode, "initial", (torch.zeros((1, 4, 8)), torch.ones((1, 4), dtype=torch.long)))
    try:
        updater.submit("evt-1", "smiling warmly")
        deadline = time.monotonic() + 2.0
        applied = None
        enc = None
        while time.monotonic() < deadline:
            applied, enc, failed = updater.poll()
            assert failed is None
            if applied is not None:
                break
            time.sleep(0.01)
        assert applied == "evt-1"
        assert enc is not None
        assert encode_calls == ["smiling warmly"]

        # Same prompt as active -> immediate no-op acknowledgement (encoding is None).
        updater.submit("evt-2", "smiling warmly")
        applied, enc, failed = updater.poll()
        assert applied == "evt-2" and enc is None and failed is None

        # Switching back to cached initial prompt does not re-invoke encoder.
        updater.submit("evt-3", "initial")
        applied, enc, failed = updater.poll()
        assert applied == "evt-3" and enc is not None and failed is None
        assert encode_calls == ["smiling warmly"]
    finally:
        updater.close()


# ---------------------------------------------------------------------------
# 3. ViduS3Pipeline streaming step execution + InteractionCoordinator tests
# ---------------------------------------------------------------------------


def test_vidu_s3_pipeline_protocols_and_config_validation(tmp_path: Path):
    root = _make_snapshot(tmp_path)
    pipe = ViduS3Pipeline(od_config=_make_config(root, "avatar-mini", step_execution=True, streaming_output=True))
    assert supports_step_execution(pipe)
    assert supports_interaction_apply(pipe)
    assert pipe.resident is True

    # Editing rejects step_execution / streaming_output.
    with pytest.raises(ValueError, match="step execution"):
        ViduS3Pipeline(od_config=_make_config(root, "editing-mini", step_execution=True, streaming_output=False))


def test_vidu_s3_streaming_chunks_interactions_and_fmp4_mux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _make_snapshot(tmp_path)
    pipe = _wire_fake_streaming_pipeline(root, monkeypatch)
    coordinator = InteractionCoordinator.build(pipe, pipe.od_config)
    pipe._interaction_coordinator = coordinator
    assert set(STRUCTURED_HANDLER_REGISTRY["ViduS3Pipeline"]) == {"prompt", "reference", "audio"}

    portrait = Image.new("RGB", (256, 256), color=(120, 140, 160))
    ref_img = Image.new("RGB", (256, 256), color=(200, 60, 80))

    # Open-ended live stream: no static audio_path, audio arrives via session.interaction.
    state = StepRequestState(
        request_id="req-stream-1",
        sampling=OmniDiffusionSamplingParams(seed=7, fps=24),
        prompt={"prompt": "neutral studio anchor", "multi_modal_data": {"image": portrait}},
    )
    pipe.prepare_encode(state)
    stream = state.extra[VIDU_S3_STREAM_STATE_KEY]
    assert stream.total_body_chunks is None
    assert pipe.peek_chunk_media(state).num_media_frames == 13
    assert pipe.backbone.calls[0]["mode"] == "prefill"

    # Enqueue live PCM16 audio (0.5 s @ 24 kHz mono) before chunk 0.
    pcm_half_sec = (np.ones(12_000, dtype=np.int16) * 4000).tobytes()
    coordinator.enqueue_parts(
        state,
        event_id="aud-0",
        received_at=1.0,
        parts=[("audio", {"action": "append", "pcm_b64": pybase64.b64encode(pcm_half_sec).decode("ascii")})],
        transition_chunks=None,
    )
    pipe.apply_interaction_at_chunk_boundary(state)
    assert stream.audio_buffer.buffered_samples == CHUNK_SAMPLES

    # Step 0 -> 13 frames + 26 000 audio samples (2000 lead + 24000 chunk).
    res0 = pipe.denoise_step(None, states=[state])  # type: ignore[arg-type]
    assert res0 == {"req-stream-1": None}
    out0 = pipe.post_decode(state)
    payload0 = vidu_s3_post_process(out0.output)
    frames0 = payload0["video"][0]
    audio0 = payload0["audio"][0]
    assert frames0.shape == (13, 64, 64, 3)
    assert frames0.dtype == np.uint8
    assert audio0.shape == (2, CHUNK_SAMPLES + MUX_LEAD_SAMPLES)
    assert payload0["audio_sample_rate"] == 48_000
    assert not state.request_denoise_completed
    assert pipe.peek_chunk_media(state).num_media_frames == 12

    # Rolling HR reference encoded from unwatermarked all-zero frames -> mean must be 0.0!
    assert abs(float(pipe.vae.encode_calls[-1].mean())) < 1e-6

    # Mid-stream interactions before chunk 1: prompt switch + reference prepare/batch + audio append & finish.
    coordinator.enqueue_parts(
        state,
        event_id="ref-prep-1",
        received_at=2.0,
        parts=[("reference", {"action": "prepare", "reference_id": "mug", "image": _image_to_data_uri(ref_img)})],
        transition_chunks=None,
    )
    coordinator.enqueue_parts(
        state,
        event_id="ref-batch-1",
        received_at=2.1,
        parts=[("reference", {"action": "batch", "active_reference_ids": ["mug"]})],
        transition_chunks=None,
    )
    coordinator.enqueue_parts(
        state,
        event_id="prompt-1",
        received_at=2.2,
        parts=[("prompt", {"prompt": "excited product demo"})],
        transition_chunks=None,
    )
    coordinator.enqueue_parts(
        state,
        event_id="aud-1",
        received_at=2.3,
        parts=[("audio", {"action": "append", "pcm_b64": pybase64.b64encode(pcm_half_sec).decode("ascii")})],
        transition_chunks=None,
    )
    coordinator.enqueue_parts(
        state,
        event_id="aud-fin",
        received_at=2.4,
        parts=[("audio", {"action": "finish"})],
        transition_chunks=None,
    )

    # Wait briefly for AsyncPromptUpdater worker thread to encode the new prompt.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        pipe.apply_interaction_at_chunk_boundary(state)
        if stream.prompt_dirty:
            break
        time.sleep(0.01)

    assert len(stream.active_references) == 1
    assert stream.prompt_dirty is True

    # Step 1 -> 12 frames + 24 000 audio samples; stream finishes because audio buffer is drained & finished.
    res1 = pipe.denoise_step(None, states=[state])  # type: ignore[arg-type]
    assert res1 == {"req-stream-1": None}
    out1 = pipe.post_decode(state)
    payload1 = vidu_s3_post_process(out1.output)
    frames1 = payload1["video"][0]
    audio1 = payload1["audio"][0]
    assert frames1.shape == (12, 64, 64, 3)
    assert audio1.shape == (2, CHUNK_SAMPLES)
    assert state.request_denoise_completed is True

    # Verify backbone saw the updated prompt and the live reference image on chunk 1.
    assert pipe.backbone.calls[-1]["mode"] == "decode"
    assert pipe.backbone.calls[-1]["has_prompt"] is True
    assert pipe.backbone.calls[-1]["num_refs"] == 1

    # Verify FragmentedMP4VideoEncoder muxes both chunks + trailer cleanly into fMP4 bytes.
    muxer = FragmentedMP4VideoEncoder(fps=24)
    part0 = muxer.encode(frames0, audio0, audio_sample_rate=48_000)
    part1 = muxer.encode(frames1, audio1, audio_sample_rate=48_000)
    trailer = muxer.close()
    fmp4 = part0 + part1 + trailer
    assert b"ftyp" in fmp4 and b"moof" in fmp4 and b"mdat" in fmp4

    # Validation guard: > 3 active references is rejected.
    with pytest.raises(ValueError, match="0 to 3"):
        coordinator.enqueue_parts(
            state,
            event_id="ref-too-many",
            received_at=3.0,
            parts=[("reference", {"action": "batch", "active_reference_ids": ["a", "b", "c", "d"]})],
            transition_chunks=None,
        )

    pipe.release_step_request(state)
    assert VIDU_S3_STREAM_STATE_KEY not in state.extra


# ---------------------------------------------------------------------------
# 4. Disaggregated 2-stage (4+4) pipeline + deploy YAML + registry tests
# ---------------------------------------------------------------------------


def test_disaggregated_two_stage_avatar_pipeline_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _make_snapshot(tmp_path)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3_disagg.get_world_group",
        lambda: SimpleNamespace(world_size=1, rank=0, rank_in_group=0, device_group=None),
    )

    stage0_cfg = _make_config(root, "avatar-mini", step_execution=False, streaming_output=False)
    stage0 = ViduS3AvatarBackbonePipeline(od_config=stage0_cfg)
    stage0.loaded = True
    stage0.backbone = _FakeBackbone()
    stage0.audio_vae = _DeterministicDac()
    stage0.speech_encoder = _DeterministicSpeech()
    stage0._audio_encoder = StreamingAvatarAudioEncoder(
        stage0.audio_vae, stage0.speech_encoder, device=torch.device("cpu")
    )

    stage1_cfg = _make_config(root, "avatar-mini", step_execution=False, streaming_output=False)
    stage1 = ViduS3AvatarRefinerPipeline(od_config=stage1_cfg)
    stage1.loaded = True
    stage1.refiner = _FakeRefiner()
    stage1.vae = _FakeVideoCodec()

    portrait = Image.new("RGB", (256, 256), color=(90, 120, 150))
    ref_img = Image.new("RGB", (256, 256), color=(180, 90, 60))

    cond_latent, hr_latent = stage1.encode_initial_portrait(portrait, resolution="512")
    ref_latent = stage1.encode_reference_image(ref_img, resolution="512")

    stage0.start_session(
        cond_video_latent=cond_latent,
        prompt_embed=torch.zeros((1, 4, 16)),
        prompt_mask=torch.ones((1, 4), dtype=torch.long),
        seed=11,
        references=(ref_latent,),
    )
    assert stage0.session_active is True

    # Reload while active must fail cleanly.
    with pytest.raises(RuntimeError, match="active session"):
        stage0.reload_backbone("avatar-mini")

    wave = torch.zeros((1, 2, CHUNK_SAMPLES), dtype=torch.float32)
    chunk0 = stage0.step_chunk(wave_48k=wave, references=(ref_latent,), hr_portrait_latent=hr_latent)
    # Round-trip through OmniConnector dict payload.
    restored0 = ViduS3BackboneChunkPayload.from_dict(chunk0.to_dict())
    assert restored0.is_first is True
    assert restored0.video_latent.shape[2] == 4

    out0 = stage1.refine_decode_chunk(restored0.to_dict())
    assert out0["video"][0].shape == (13, 64, 64, 3)
    assert out0["audio"][0].shape == (2, CHUNK_SAMPLES + MUX_LEAD_SAMPLES)

    chunk1 = stage0.step_chunk(wave_48k=wave, references=(ref_latent,))
    assert chunk1.is_first is False
    assert chunk1.video_latent.shape[2] == 3
    out1 = stage1.refine_decode_chunk(chunk1)
    assert out1["video"][0].shape == (12, 64, 64, 3)
    assert out1["audio"][0].shape == (2, CHUNK_SAMPLES)

    stage0.end_session()
    stage1.end_session()
    assert stage0.session_active is False

    # Hot-reload while idle succeeds (stubbing load_backbone to avoid real checkpoint reads).
    reloaded_backbone = _FakeBackbone()
    monkeypatch.setattr(stage0, "load_backbone", lambda: reloaded_backbone)
    stage0.reload_backbone("avatar-mini")
    assert stage0.backbone is reloaded_backbone


def test_disagg_registries_and_yaml_config():
    for cls_name in ("ViduS3AvatarBackbonePipeline", "ViduS3AvatarRefinerPipeline"):
        assert cls_name in _DIFFUSION_MODELS
        assert cls_name in DIFFUSION_MERGED_LORA_REGISTRY
        meta = get_diffusion_model_metadata(cls_name)
        assert meta.final_output_type == "video"
    assert _DIFFUSION_POST_PROCESS_FUNCS["ViduS3AvatarRefinerPipeline"] == "get_vidu_s3_post_process_func"

    yaml_path = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / "vidu_s3_avatar_disagg.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["async_chunk"] is True
    assert len(cfg["stages"]) == 2
    assert cfg["stages"][0]["model_arch"] == "ViduS3AvatarBackbonePipeline"
    assert cfg["stages"][1]["model_arch"] == "ViduS3AvatarRefinerPipeline"
    assert cfg["stages"][0]["parallel_config"]["tensor_parallel_size"] == 4
    assert cfg["stages"][1]["parallel_config"]["ulysses_degree"] == 4


# ---------------------------------------------------------------------------
# 5. /v1/realtime/video audio_reference + control message size tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_realtime_video_handler_decodes_image_and_audio_reference():
    assert _MAX_CONTROL_MESSAGE_SIZE >= 4 * 1024 * 1024

    fake_engine = SimpleNamespace(
        default_sampling_params_list=[OmniDiffusionSamplingParams()],
        stage_configs=[],
    )
    handler = OmniStreamingVideoOutputHandler(engine_client=fake_engine)  # type: ignore[arg-type]

    portrait = Image.new("RGB", (64, 64), color=(50, 100, 150))
    req = VideoGenerationRequest(
        prompt="live avatar greeting",
        image_reference={"image_url": _image_to_data_uri(portrait)},
        audio_reference=AudioReference(audio_url=_wav_to_data_uri(seconds=0.5)),
        fps=24,
        num_frames=25,
    )
    temp_paths: list[str] = []
    prompt, gen_params, vp = await handler._build_prompt_and_sampling_params(req, temp_paths=temp_paths)
    try:
        assert isinstance(prompt["multi_modal_data"]["image"], Image.Image)
        audio_path = prompt["multi_modal_data"]["audio"]
        assert isinstance(audio_path, str) and Path(audio_path).is_file()
        assert temp_paths == [audio_path]
        assert gen_params.fps == 24
        assert vp.num_frames == 25
    finally:
        for p in temp_paths:
            Path(p).unlink(missing_ok=True)
