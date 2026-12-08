# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Disaggregated two-stage Vidu S3 Avatar pipelines for real-time 8-GPU (4+4) serving.

Mirrors upstream S3-Engine's disjoint 4+4 GPU topology (``configs/engine/avatar_infer.yaml``):

* **Stage 0** (:class:`ViduS3AvatarBackbonePipeline`) — runs on GPUs 4–7.
  Owns the Avatar audio encoders (DAC + Wav2Vec2 on rank 0), optional T5Gemma,
  and the Backbone (Pro TP4 or Mini CP4). Consumes 0.5 s audio chunks +
  mid-stream prompt/reference updates and emits compact ``ViduS3BackboneChunk``
  payloads for OmniConnector (``SharedMemoryConnector`` / ``NixlConnector``).
  Supports ``reload_backbone()`` to hot-switch between ``avatar-pro`` and
  ``avatar-mini`` while no session is active.

* **Stage 1** (:class:`ViduS3AvatarRefinerPipeline`) — runs on GPUs 0–3.
  Owns the Avatar Refiner (CP4) and Wan2.2 + LightVAE codec (spatially sharded
  across the 4 ranks). Encodes initial portraits / live reference images on
  demand, refines each incoming low-res window against the rolling high-res
  reference frame, causally decodes via LightVAE, applies the mandatory
  ``AI-generated`` watermark, and emits ``(frames_uint8, audio_48k)`` chunks
  for ``/v1/realtime/video`` fMP4 streaming.
"""

from __future__ import annotations

import gc
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportAudioOutput, SupportImageInput

from .conditioning import (
    AUDIO_SAMPLE_RATE,
    DacAudioVAE,
    Wav2Vec2Encoder,
    canvas_size,
    load_avatar_reference,
    load_image,
)
from .layers import validate_attention_backend, validate_i0_renoise_t
from .pipeline_vidu_s3 import (
    HF_WAV2VEC,
    RESOLUTION_PRESETS,
    get_vidu_s3_post_process_func,
    resolve_model_root,
    validate_parallelism,
)
from .streaming import (
    MUX_LEAD_SAMPLES,
    StreamingAvatarAudioEncoder,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    watermark_frames,
)
from .vae import ViduS3VideoCodec
from .weights import ViduS3Checkpoint

AVATAR_VARIANTS = ("avatar-pro", "avatar-mini")


@dataclass
class ViduS3BackboneChunkPayload:
    """Inter-stage transfer payload produced by Stage 0 and consumed by Stage 1."""

    video_latent: torch.Tensor  # [1, 48, 4|3, H_l, W_l] on CPU
    audio_ref: torch.Tensor  # [1, 64, 25] on CPU
    waveform: torch.Tensor  # [2, 24000] float32 @ 48 kHz on CPU
    latent_start: int
    is_first: bool
    seed: int
    hr_portrait_latent: torch.Tensor | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_latent": self.video_latent,
            "audio_ref": self.audio_ref,
            "waveform": self.waveform,
            "latent_start": self.latent_start,
            "is_first": self.is_first,
            "seed": self.seed,
            "hr_portrait_latent": self.hr_portrait_latent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ViduS3BackboneChunkPayload:
        return cls(
            video_latent=data["video_latent"],
            audio_ref=data["audio_ref"],
            waveform=data["waveform"],
            latent_start=int(data["latent_start"]),
            is_first=bool(data["is_first"]),
            seed=int(data["seed"]),
            hr_portrait_latent=data.get("hr_portrait_latent"),
        )


def _frames_to_uint8_nhwc(frames: torch.Tensor) -> np.ndarray:
    """Convert ``[1, 3, F, H, W]`` float32 in ``[-1, 1]`` to ``[F, H, W, 3]`` uint8."""
    return frames[0].permute(1, 2, 3, 0).clamp(-1.0, 1.0).mul(127.5).add(127.5).byte().cpu().numpy()


class ViduS3AvatarBackbonePipeline(nn.Module, SupportAudioInput):
    """Stage 0 disaggregated pipeline: Audio Encoders + Avatar Backbone (Pro TP4 / Mini CP4)."""

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = False
    dummy_run_num_frames: ClassVar[int] = 0
    weights_sources: ClassVar[list] = []

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        cfg = getattr(od_config, "model_config", None) or {}
        variant_str = str(cfg.get("model_variant", "avatar-pro"))
        if variant_str not in AVATAR_VARIANTS:
            raise ValueError(f"ViduS3AvatarBackbonePipeline requires model_variant in {AVATAR_VARIANTS}")
        self.model_variant = variant_str
        self.revision = od_config.revision
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)
        self.backbone_gemm_backend: str | None = cfg.get("backbone_gemm_backend")
        self.attention_backend: str = validate_attention_backend(cfg.get("attention_backend"))
        self.i0_renoise_t: float = validate_i0_renoise_t(cfg.get("i0_renoise_t", 0.0))
        self.sink_clean: bool | None = cfg.get("sink_clean")
        raw_ts = cfg.get("timesteps")
        self.timesteps: tuple[float, ...] | None = tuple(float(t) for t in raw_ts) if raw_ts is not None else None
        self.checkpoint = ViduS3Checkpoint.from_snapshot(
            self.model_root,
            variant_str,
            backbone_gemm_backend=self.backbone_gemm_backend,
            validate=False,
        )
        self.variant = self.checkpoint.variant
        validate_parallelism(od_config, self.variant)
        self.device = get_local_device()
        self.loaded = False
        self.session_active = False

        self.backbone: nn.Module | None = None
        self.audio_vae: DacAudioVAE | None = None
        self.speech_encoder: Wav2Vec2Encoder | None = None
        self._audio_encoder: StreamingAvatarAudioEncoder | None = None
        self._head_latent: torch.Tensor | None = None
        self._resolution: tuple[int, int] | None = None
        self._latent_start: int = 0
        self._seed: int = 42

    def load_backbone(self) -> nn.Module:
        if self.variant == "pro":
            from .moe_backbone import ViduS3MoEBackbone

            return ViduS3MoEBackbone(
                path=self.checkpoint.backbone,
                device=self.device,
                task="avatar",
                timesteps=self.timesteps,
                i0_renoise_t=self.i0_renoise_t,
                sink_clean=self.sink_clean,
                attention_backend=self.attention_backend,
                tp_group=get_world_group().device_group,
            )
        from .dense_backbone import ViduS3DenseBackbone

        sp_group = get_sp_group()
        cp_group = sp_group.device_group if sp_group.world_size > 1 else None
        return ViduS3DenseBackbone(
            path=self.checkpoint.backbone,
            device=self.device,
            task="avatar",
            gemm_backend=self.backbone_gemm_backend,
            timesteps=self.timesteps,
            i0_renoise_t=self.i0_renoise_t,
            sink_clean=self.sink_clean,
            attention_backend=self.attention_backend,
            cp_group=cp_group,
        )

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        conditioning_rank = get_world_group().rank_in_group == 0
        if conditioning_rank:
            self.audio_vae = DacAudioVAE(self.model_root / "audio_vae")
            local_w2v = self.model_root / "local" / "wav2vec"
            w2v_path = str(local_w2v) if local_w2v.is_dir() else HF_WAV2VEC
            self.speech_encoder = Wav2Vec2Encoder(w2v_path, device=self.device)
            self._audio_encoder = StreamingAvatarAudioEncoder(self.audio_vae, self.speech_encoder, device=self.device)
        self.backbone = self.load_backbone()
        for param in self.parameters():
            param.is_checkpoint_optional = True
        self.loaded = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.ensure_loaded()
        for weight in weights:
            del weight
        return set()

    def reload_backbone(self, model_variant: str) -> None:
        """Hot-switch between ``avatar-pro`` and ``avatar-mini`` while idle."""
        if self.session_active:
            raise RuntimeError("Cannot reload Avatar backbone during an active session")
        if model_variant not in AVATAR_VARIANTS:
            raise ValueError(f"model_variant must be one of {AVATAR_VARIANTS}, got {model_variant!r}")
        new_variant = model_variant.split("-", 1)[1]
        validate_parallelism(self.od_config, new_variant)
        self.backbone = None
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()
        self.model_variant = model_variant
        self.variant = new_variant
        self.model_root = resolve_model_root(str(self.od_config.model), self.revision, model_variant)
        self.checkpoint = ViduS3Checkpoint.from_snapshot(
            self.model_root,
            model_variant,
            backbone_gemm_backend=self.backbone_gemm_backend,
            validate=False,
        )
        self.backbone = self.load_backbone()

    def start_session(
        self,
        *,
        cond_video_latent: torch.Tensor,
        prompt_embed: torch.Tensor,
        prompt_mask: torch.Tensor,
        seed: int = 42,
        references: tuple[torch.Tensor, ...] = (),
    ) -> None:
        """Run Avatar prefill (chunk 0) with the initial portrait latent and silent head audio."""
        if self.backbone is None or self._audio_encoder is None:
            raise RuntimeError("Stage 0 backbone and audio encoder must be initialized before start_session")
        self.backbone.reset()
        self._audio_encoder.reset()
        head_audio, head_speech = self._audio_encoder.encode_head()
        resolution = (int(cond_video_latent.shape[-2]) * 16, int(cond_video_latent.shape[-1]) * 16)
        req = ViduS3AvatarBackboneRequest(
            prompt=prompt_embed,
            prompt_mask=prompt_mask,
            audio_ref=head_audio,
            speech_cond=head_speech,
            resolution=resolution,
            seed=seed,
            cond_video_latent=cond_video_latent,
            references=references,
            mode="prefill",
            cache_references=True,
        )
        self._head_latent = self.backbone.infer(req).cpu()
        self._resolution = resolution
        self._latent_start = 0
        self._seed = seed
        self.session_active = True

    def step_chunk(
        self,
        *,
        wave_48k: torch.Tensor,
        prompt_embed: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        references: tuple[torch.Tensor, ...] = (),
        hr_portrait_latent: torch.Tensor | None = None,
    ) -> ViduS3BackboneChunkPayload:
        """Run one 0.5 s body chunk and return the Stage 0 -> Stage 1 transfer payload."""
        if not self.session_active or self._resolution is None or self.backbone is None or self._audio_encoder is None:
            raise RuntimeError("Call start_session() before step_chunk()")
        audio_ref, speech_cond = self._audio_encoder.encode_body_chunk(wave_48k)
        req = ViduS3AvatarBackboneRequest(
            prompt=prompt_embed,
            prompt_mask=prompt_mask,
            audio_ref=audio_ref,
            speech_cond=speech_cond,
            resolution=self._resolution,
            seed=self._seed,
            references=references,
            mode="decode",
            cache_references=True,
        )
        body_latent = self.backbone.infer(req).cpu()
        is_first = self._head_latent is not None
        if self._head_latent is not None:
            window = torch.cat((self._head_latent, body_latent), dim=2)
            self._head_latent = None
        else:
            window = body_latent
        payload = ViduS3BackboneChunkPayload(
            video_latent=window,
            audio_ref=audio_ref.cpu(),
            waveform=wave_48k[0].cpu(),
            latent_start=self._latent_start,
            is_first=is_first,
            seed=self._seed,
            hr_portrait_latent=hr_portrait_latent if is_first else None,
        )
        self._latent_start += int(window.shape[2])
        return payload

    def end_session(self) -> None:
        if self.backbone is not None:
            self.backbone.reset()
        if self._audio_encoder is not None:
            self._audio_encoder.reset()
        self._head_latent = None
        self._resolution = None
        self._latent_start = 0
        self.session_active = False

    def forward(self, request: Any) -> DiffusionOutput:
        if hasattr(request, "is_dummy_run") and request.is_dummy_run():
            return DiffusionOutput(output=None)
        raise NotImplementedError(
            "ViduS3AvatarBackbonePipeline is a streaming Stage 0 component; use start_session()/step_chunk()."
        )


class ViduS3AvatarRefinerPipeline(nn.Module, SupportImageInput, SupportAudioOutput):
    """Stage 1 disaggregated pipeline: Avatar Refiner (CP4) + LightVAE causal decoder."""

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = False
    dummy_run_num_frames: ClassVar[int] = 0
    audio_sample_rate: ClassVar[int] = AUDIO_SAMPLE_RATE
    weights_sources: ClassVar[list] = []

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        cfg = getattr(od_config, "model_config", None) or {}
        variant_str = str(cfg.get("model_variant", "avatar-pro"))
        if variant_str not in AVATAR_VARIANTS:
            raise ValueError(f"ViduS3AvatarRefinerPipeline requires model_variant in {AVATAR_VARIANTS}")
        self.revision = od_config.revision
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)
        self.refiner_gemm_backend: str | None = cfg.get("refiner_gemm_backend")
        self.attention_backend: str = validate_attention_backend(cfg.get("attention_backend"))
        self.checkpoint = ViduS3Checkpoint.from_snapshot(
            self.model_root,
            variant_str,
            refiner_gemm_backend=self.refiner_gemm_backend,
            validate=False,
        )
        self.device = get_local_device()
        self.loaded = False

        self.refiner: nn.Module | None = None
        self.vae: ViduS3VideoCodec | None = None
        self._rolling_reference: torch.Tensor | None = None

    def load_refiner(self) -> nn.Module:
        from .dense_refiner import ViduS3DenseRefiner

        return ViduS3DenseRefiner(
            path=self.checkpoint.refiner,
            device=self.device,
            task="avatar",
            gemm_backend=self.refiner_gemm_backend,
            attention_backend=self.attention_backend,
            cp_group=get_world_group().device_group,
        )

    def load_vae(self) -> ViduS3VideoCodec:
        from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

        from .pipeline_vidu_s3 import HF_VIDEO_VAE, VIDEO_VAE_FILE

        candidates = (
            self.model_root / "local" / "video_vae" / VIDEO_VAE_FILE,
            self.model_root / VIDEO_VAE_FILE,
        )
        wan_path = next((c for c in candidates if c.is_file()), None)
        if wan_path is None:
            folder = download_weights_from_hf_specific(
                HF_VIDEO_VAE,
                cache_dir=None,
                allow_patterns=[VIDEO_VAE_FILE],
                require_all=True,
            )
            wan_path = self.model_root.__class__(folder) / VIDEO_VAE_FILE
        world = get_world_group()
        return ViduS3VideoCodec(
            wan_path,
            self.model_root / "lightvae" / "decoder.safetensors",
            group=world.device_group if world.world_size > 1 else None,
            device=self.device,
        )

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        self.refiner = self.load_refiner()
        self.vae = self.load_vae()
        for param in self.parameters():
            param.is_checkpoint_optional = True
        self.loaded = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.ensure_loaded()
        for weight in weights:
            del weight
        return set()

    def encode_initial_portrait(
        self,
        portrait_source: Any,
        *,
        resolution: str = "512",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the portrait at backbone LR (for Stage 0) and refiner 2x HR (for Stage 1)."""
        if self.vae is None:
            raise RuntimeError("Stage 1 VAE must be initialized before encode_initial_portrait")
        from .conditioning import image_size

        side = float(RESOLUTION_PRESETS[resolution])
        width, height = image_size(portrait_source, "Avatar portrait")
        w, h = canvas_size(side, width / height)
        img_lr = load_image(portrait_source, size=(w, h)).to(self.device)
        img_hr = load_image(portrait_source, size=(2 * w, 2 * h)).to(self.device)
        cond_latent = self.vae.encode(img_lr, image=True).cpu()
        hr_reference = self.vae.encode(img_hr, image=True).cpu()
        self._rolling_reference = hr_reference.to(self.device)
        reset_vae = getattr(self.vae, "reset_decode_cache", None)
        if callable(reset_vae):
            reset_vae()
        return cond_latent, hr_reference

    def encode_reference_image(self, image_source: Any, *, resolution: str = "512") -> torch.Tensor:
        """Encode one live Avatar reference image on the backbone grid for Stage 0."""
        if self.vae is None:
            raise RuntimeError("Stage 1 VAE must be initialized before encode_reference_image")
        side = float(RESOLUTION_PRESETS[resolution])
        pixels = load_avatar_reference(image_source, side).to(self.device)
        return self.vae.encode(pixels, image=True).cpu()

    def refine_decode_chunk(
        self,
        chunk: ViduS3BackboneChunkPayload | dict[str, Any],
    ) -> dict[str, Any]:
        """Refine and causally decode one Stage 0 chunk into watermarked uint8 frames + 48 kHz audio."""
        if self.refiner is None or self.vae is None:
            raise RuntimeError("Stage 1 refiner and VAE must be initialized before refine_decode_chunk")
        payload = (
            chunk if isinstance(chunk, ViduS3BackboneChunkPayload) else ViduS3BackboneChunkPayload.from_dict(chunk)
        )
        if payload.is_first:
            reset_vae = getattr(self.vae, "reset_decode_cache", None)
            if callable(reset_vae):
                reset_vae()
            if payload.hr_portrait_latent is not None:
                self._rolling_reference = payload.hr_portrait_latent.to(self.device)

        req = ViduS3AvatarRefinerRequest(
            video_latent=payload.video_latent.to(self.device),
            audio_ref=payload.audio_ref.to(self.device),
            reference_latent=self._rolling_reference,
            latent_start=payload.latent_start,
            seed=payload.seed,
        )
        refined = self.refiner.infer(req)
        frames = self.vae.decode_chunk(refined)
        # Update rolling HR reference BEFORE watermarking so the stamp never feeds back.
        self._rolling_reference = self.vae.encode(frames[:, :, -1:], image=True)
        watermarked = watermark_frames(frames)
        frames_uint8 = _frames_to_uint8_nhwc(watermarked)
        wave = payload.waveform
        if payload.is_first:
            wave = F.pad(wave, (MUX_LEAD_SAMPLES, 0))
        return {
            "video": [frames_uint8],
            "audio": [wave.cpu().float().numpy()],
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "fps": 24,
        }

    def end_session(self) -> None:
        self._rolling_reference = None
        if self.vae is not None:
            reset_vae = getattr(self.vae, "reset_decode_cache", None)
            if callable(reset_vae):
                reset_vae()

    def forward(self, request: Any) -> DiffusionOutput:
        if hasattr(request, "is_dummy_run") and request.is_dummy_run():
            return DiffusionOutput(output=None)
        raise NotImplementedError(
            "ViduS3AvatarRefinerPipeline is a streaming Stage 1 component; use refine_decode_chunk()."
        )


__all__ = [
    "ViduS3AvatarBackbonePipeline",
    "ViduS3AvatarRefinerPipeline",
    "ViduS3BackboneChunkPayload",
    "get_vidu_s3_post_process_func",
]
