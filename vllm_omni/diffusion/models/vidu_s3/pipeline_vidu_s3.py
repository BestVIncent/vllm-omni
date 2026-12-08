# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 pipeline for vLLM-Omni.

Supports Avatar (audio-driven talking-head) and Editing (reference-guided
video editing) for both the Mini (Dense INT8, 1 GPU or CP4) and Pro
(MoE W4A8, TP4) variants.

Scope: offline, one request at a time, no batching, no step execution, no CFG,
no LoRA, no offload, no CUDA graphs. Avatar runs 3 denoise steps; Editing 2.

Model directory layout (from ``model_index.json``)::

    <root>/
    ├── model_index.json               # _class_name: "ViduS3Pipeline"
    ├── <variant>/backbone/quantized/  # DiT weights (Mini INT8 or Pro W4A8)
    ├── refiner/<task>/quantized/      # Refiner weights
    ├── local/video_vae/Wan2.2_VAE.pth # optional local copy; otherwise fetched from Wan-AI
    ├── lightvae/decoder.safetensors   # LightVAE EMA decoder (student)
    ├── audio_vae/                     # DAC audio VAE
    └── local/
        ├── text_encoder/              # T5Gemma-9B (optional; falls back to HF)
        └── wav2vec/                   # Wav2Vec2 (optional; falls back to HF)

Request extra_args
------------------
Avatar:
  image_path (str):  portrait image for the talking head.
  audio_path (str):  driving audio; resampled to 48 kHz if needed.
  backbone_resolution (str):  "384", "512", "768", "360p", "480p", … (default "512")
Editing:
  video_path (str):  source video to edit.
  reference_image_paths (list[str]):  1-2 reference images.
  backbone_resolution (str):  same presets as above.

Registry (vllm_omni/diffusion/registry.py)::

    "ViduS3Pipeline": ("vidu_s3", "pipeline_vidu_s3", "ViduS3Pipeline")
    "ViduS3Pipeline": "get_vidu_s3_post_process_func"
"""

from __future__ import annotations

import gc
import os
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.interaction.mixin import InteractionMixin
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportAudioOutput, SupportImageInput
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

from .conditioning import (
    AUDIO_SAMPLE_RATE,
    CHUNK_SAMPLES,
    DacAudioVAE,
    Wav2Vec2Encoder,
    build_avatar_audio,
    canvas_size,
    image_size,
    load_avatar_audio,
    load_avatar_reference,
    load_image,
    load_video,
    probe_editing_source,
)
from .interaction import VIDU_S3_STREAM_STATE_KEY
from .layers import validate_attention_backend, validate_i0_renoise_t
from .streaming import (
    MUX_LEAD_SAMPLES,
    AsyncPromptUpdater,
    StreamingAudioBuffer,
    StreamingAvatarAudioEncoder,
    ViduS3AvatarStreamState,
)
from .utils import (
    AvatarReferenceChange,
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
    frames_for_duration,
    parse_avatar_reference_timeline,
    parse_prompt_timeline,
    watermark_frames,
)
from .vae import ViduS3VideoCodec
from .weights import ViduS3Checkpoint

logger = init_logger(__name__)

HF_TEXT_ENCODER = "google/t5gemma-9b-9b-prefixlm-it"
HF_WAV2VEC = "facebook/wav2vec2-base-960h"
HF_VIDEO_VAE = "Wan-AI/Wan2.2-TI2V-5B"
VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MAX_TEXT_TOKENS = 4096
DEFAULT_MAX_AVATAR_FRAMES = 1441

# Reading a request's media can fail on the client's side: unreadable files, or
# ffmpeg refusing a stream. Every rank must hear about it, so rank 0 turns these
# into a client error before the other ranks block waiting for the payload.
INPUT_ERRORS = (OSError, subprocess.CalledProcessError)

RESOLUTION_PRESETS: dict[str, int] = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}
MODEL_VARIANTS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")
RESIDENT_MODES = ("staged", "resident", "auto")
_AUTO_RESIDENT_MIN_BYTES = 64 * (1024**3)


def _resolve_resident_mode(mode: str, device: torch.device) -> bool:
    """Resolve ``resident_mode`` ('staged', 'resident', or 'auto') to a boolean."""
    if mode not in RESIDENT_MODES:
        raise ValueError(f"resident_mode must be one of {', '.join(RESIDENT_MODES)}, got {mode!r}")
    if mode == "staged":
        return False
    if mode == "resident":
        return True
    if not torch.accelerator.is_available() or device.type == "cpu":
        return False
    try:
        mem_info = getattr(torch.accelerator, "get_memory_info", None)
        if callable(mem_info):
            _, total_bytes = mem_info(device)
            return int(total_bytes) >= _AUTO_RESIDENT_MIN_BYTES
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# Post-process hook (registered in registry.py)
# ---------------------------------------------------------------------------


def vidu_s3_post_process(output: tuple[bytes, int | None] | dict, output_type: str = "np") -> dict:
    """Convert (mp4_bytes, sample_rate|None) or a streaming chunk dict to DiffusionOutput payload."""
    del output_type
    if isinstance(output, dict):
        return output
    video_bytes, sample_rate = output
    result: dict = {"video": [video_bytes], "fps": 24}
    if sample_rate is not None:
        result.update(audio=[None], audio_sample_rate=sample_rate)
    return result


def get_vidu_s3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    return vidu_s3_post_process


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ViduS3Pipeline(InteractionMixin, nn.Module, SupportImageInput, SupportAudioInput, SupportAudioOutput):
    """Vidu S3 Avatar / Editing pipeline.

    **Loading.**  ``__init__`` only validates the configuration and reads
    ``model_index.json`` to resolve the task/variant, so the pipeline can be
    constructed from a local snapshot without tensor files. A Hub model resolves
    its selected partition during construction. :meth:`ensure_loaded` builds the
    text encoder and the Avatar audio stack.  The VAE, backbone and refiner
    load inside each request one stage at a time and are released after their
    stage, so only the largest stage is resident (see :meth:`release`).

    **Weight loading.**  Every component reads its own checkpoint and every
    parameter is marked ``is_checkpoint_optional = True``, so the loader's
    strict missing-weight check passes with an empty ``weights_sources``.

    Registered as ``ViduS3Pipeline`` in ``_DIFFUSION_MODELS``.

    Configuration via ``model_config`` (the ``Omni(model_config=...)`` field)::

        model_variant (str):
            "avatar-pro" | "avatar-mini" | "editing-pro" | "editing-mini"
            (default: "avatar-pro")
        text_encoder_device (str | torch.device):
            Where rank 0 keeps the 17 GiB T5Gemma encoder when
            tensor_parallel_size=1; defaults to rank 0's device. "cpu", or a GPU
            that no rank uses, keeps it off the video GPUs. With TP every rank
            keeps its shard on its own device, so the option is rejected.
    """

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = True
    denoise_step_updates_state: ClassVar[bool] = True
    dummy_run_num_frames: ClassVar[int] = 0
    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True
    audio_sample_rate: ClassVar[int] = AUDIO_SAMPLE_RATE

    # Empty: all weights loaded lazily; loader skips the strict check.
    weights_sources: ClassVar[list] = []

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        validate_configuration(od_config)

        cfg = getattr(od_config, "model_config", None) or {}
        variant_str = str(cfg.get("model_variant", "avatar-pro"))
        if variant_str not in MODEL_VARIANTS:
            raise ValueError(f"model_variant must be one of {', '.join(MODEL_VARIANTS)}")
        expected_task = variant_str.split("-", 1)[0]
        if od_config.task_type is not None and od_config.task_type != expected_task:
            raise ValueError(f"task_type={od_config.task_type!r} does not match model_variant={variant_str!r}")
        # T5Gemma splits only over TP ranks. With TP every rank keeps its shard on
        # its own device; one shared device would stack every shard on one card.
        # Without TP it is a single 17 GiB copy on rank 0, which does not fit
        # beside the Mini backbone on a 32 GiB card and may move elsewhere.
        self.text_encoder_sharded = od_config.parallel_config.tensor_parallel_size > 1
        if self.text_encoder_sharded and cfg.get("text_encoder_device") is not None:
            raise ValueError("text_encoder_device requires tensor_parallel_size=1")
        self.text_encoder_device = torch.device(cfg.get("text_encoder_device") or get_local_device())
        self.revision = od_config.revision
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)

        self.backbone_gemm_backend: str | None = cfg.get("backbone_gemm_backend")
        self.refiner_gemm_backend: str | None = cfg.get("refiner_gemm_backend")
        self.attention_backend: str = validate_attention_backend(cfg.get("attention_backend"))
        self.i0_renoise_t: float = validate_i0_renoise_t(cfg.get("i0_renoise_t", 0.0))
        sink_clean = cfg.get("sink_clean")
        if sink_clean is not None and not isinstance(sink_clean, bool):
            raise ValueError("sink_clean must be a boolean")
        self.sink_clean: bool | None = sink_clean
        raw_timesteps = cfg.get("timesteps")
        self.timesteps: tuple[float, ...] | None = (
            tuple(float(t) for t in raw_timesteps) if raw_timesteps is not None else None
        )
        max_num_frames = cfg.get("max_num_frames", DEFAULT_MAX_AVATAR_FRAMES)
        if isinstance(max_num_frames, bool) or not isinstance(max_num_frames, int) or max_num_frames < 25:
            raise ValueError(f"max_num_frames must be an integer >= 25, got {max_num_frames!r}")
        self.max_num_frames: int = max_num_frames

        # Cheap metadata read (no tensor load) so task/variant are available
        # without touching checkpoint files.
        self.checkpoint = ViduS3Checkpoint.from_snapshot(
            self.model_root,
            variant_str,
            backbone_gemm_backend=self.backbone_gemm_backend,
            refiner_gemm_backend=self.refiner_gemm_backend,
            validate=False,
        )
        self.task = self.checkpoint.task  # "avatar" | "editing"
        self.variant = self.checkpoint.variant  # "pro" | "mini"
        validate_parallelism(od_config, self.variant)

        self.device = get_local_device()
        default_resident_mode = "resident" if (od_config.step_execution or od_config.streaming_output) else "staged"
        self.resident_mode: str = str(cfg.get("resident_mode", default_resident_mode)).lower()
        self.resident: bool = _resolve_resident_mode(self.resident_mode, self.device)
        self.loaded = False

        # Component holders; populated by ensure_loaded().
        self.backbone: nn.Module | None = None
        self.refiner: nn.Module | None = None
        self.vae: ViduS3VideoCodec | None = None
        self.tokenizer = None
        self.text_encoder: nn.Module | None = None
        self.audio_vae: DacAudioVAE | None = None
        self.speech_encoder: Wav2Vec2Encoder | None = None

    # ── lazy component loading ───────────────────────────────────────────────

    def wan_vae_path(self) -> Path:
        """Resolve the Wan2.2 teacher VAE the released snapshot leaves out.

        A downloaded snapshot keeps it at ``local/video_vae/Wan2.2_VAE.pth``, or
        flat at the root; a Hub snapshot resolves the file from its own repository.
        """
        candidates = (
            self.model_root / "local" / "video_vae" / VIDEO_VAE_FILE,
            self.model_root / VIDEO_VAE_FILE,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        folder = download_weights_from_hf_specific(
            HF_VIDEO_VAE,
            cache_dir=None,
            allow_patterns=[VIDEO_VAE_FILE],
            require_all=True,
        )
        return Path(folder) / VIDEO_VAE_FILE

    def release(self) -> None:
        """Return a stage's memory to the driver.

        Requests run one stage at a time (encode, backbone, refine) and release
        each model before loading the next, so two stages never share a card.
        Only the largest single stage stays resident.
        """
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

    def ensure_loaded(self) -> None:
        """Build the conditioning encoders (idempotent).

        With TP every rank builds its T5Gemma shard, because the shards encode
        together. Otherwise rank 0 alone builds T5Gemma; it alone builds the
        Avatar audio encoders in either case, and :meth:`run` broadcasts their
        outputs. Under ``resident_mode="staged"`` (default), the video stack
        (VAE, backbone, refiner) loads per stage inside :meth:`run`; under
        ``resident_mode="resident"``, all video components load once and remain
        resident across requests.
        """
        if self.loaded:
            return
        self.checkpoint.validate()  # check shard files now that we need them
        conditioning_rank = get_world_group().rank_in_group == 0

        # ── text encoder (T5Gemma-9B, reuses vllm_omni t5_gemma_encoder) ──────
        if self.text_encoder_sharded or conditioning_rank:
            te_path = text_encoder_path(self.model_root)
            self.tokenizer = AutoTokenizer.from_pretrained(te_path)
            from vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder import T5GemmaEncoderModelTP

            # T5Gemma ships an encoder/decoder pair; only the encoder sub-config
            # describes the stack we build.
            te_config = AutoConfig.from_pretrained(te_path).encoder
            self.text_encoder = (
                T5GemmaEncoderModelTP(te_config)
                .to(device=self.text_encoder_device, dtype=torch.bfloat16)
                .eval()
                .requires_grad_(False)
            )
            load_t5gemma_weights(self.text_encoder, te_path)

        # ── audio components (Avatar only) ────────────────────────────────────
        if self.task == "avatar" and conditioning_rank:
            self.audio_vae = DacAudioVAE(self.model_root / "audio_vae")
            local_w2v = self.model_root / "local" / "wav2vec"
            w2v_path = str(local_w2v) if local_w2v.is_dir() else HF_WAV2VEC
            self.speech_encoder = Wav2Vec2Encoder(w2v_path, device=self.device)

        if self.resident:
            if self.vae is None:
                self.vae = self.load_vae()
            if self.backbone is None:
                self.backbone = self.load_backbone()
            if self.refiner is None:
                self.refiner = self.load_refiner()

        # Mark every parameter optional so the loader skips the strict check.
        for param in self.parameters():
            param.is_checkpoint_optional = True

        self.loaded = True

    def load_vae(self) -> ViduS3VideoCodec:
        return ViduS3VideoCodec(
            self.wan_vae_path(),
            self.model_root / "lightvae" / "decoder.safetensors",
            group=get_world_group().device_group if self.variant == "pro" else None,
            device=self.device,
        )

    def load_backbone(self) -> nn.Module:
        if self.variant == "pro":
            from .moe_backbone import ViduS3MoEBackbone

            return ViduS3MoEBackbone(
                path=self.checkpoint.backbone,
                device=self.device,
                task=self.task,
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
            task=self.task,
            gemm_backend=self.backbone_gemm_backend,
            timesteps=self.timesteps,
            i0_renoise_t=self.i0_renoise_t,
            sink_clean=self.sink_clean,
            attention_backend=self.attention_backend,
            cp_group=cp_group,
        )

    def load_refiner(self) -> nn.Module:
        from .dense_refiner import ViduS3DenseRefiner

        # A full Dense INT8 model (6.5-12.9 B) per rank does not fit beside a
        # Pro backbone shard, so the refiner always shards its token sequence
        # over the whole world.
        return ViduS3DenseRefiner(
            path=self.checkpoint.refiner,
            device=self.device,
            task=self.task,
            gemm_backend=self.refiner_gemm_backend,
            attention_backend=self.attention_backend,
            cp_group=get_world_group().device_group,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Trigger lazy loading and drain the (empty) weight iterator."""
        self.ensure_loaded()
        for weight in weights:
            del weight
        return set()

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        self.ensure_loaded()
        if request.is_dummy_run():
            return DiffusionOutput(output=None)

        group = get_world_group()
        try:
            payload = run_on_rank_zero(
                group,
                lambda: build_payload(request, self.task, max_num_frames=self.max_num_frames),
                client_error=OmniClientError,
            )
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc

        try:
            result = self.run(payload, group)
        except Exception as exc:
            raise RuntimeError(f"Vidu S3 inference failed: {exc}") from exc

        return DiffusionOutput(output=result, post_process_func=vidu_s3_post_process)

    # ── inference ────────────────────────────────────────────────────────────

    def run(self, payload: dict, group) -> tuple[bytes, int | None]:
        task = payload["task"]
        seed = payload["seed"]
        num_frames = payload["num_frames"]
        duration = (num_frames - 1) / 24.0 if task == "avatar" else num_frames / 24.0

        # The preset names the backbone area. The refiner doubles both axes, and
        # every canvas dimension is rounded to a 16-pixel grid.
        side = float(RESOLUTION_PRESETS[payload["resolution"]])
        w, h = canvas_size(side, payload["aspect"])

        # ── text encode ───────────────────────────────────────────────────────
        segments = parse_prompt_timeline(payload["text"], duration=max(1.0, duration + 0.5))
        if task == "editing" and len(segments) != 1:
            raise ValueError("Editing accepts one static prompt segment")
        prompts = [s.prompt for s in segments]
        if self.text_encoder_sharded:
            # Every TP rank runs its shard and receives the full embeddings.
            prompt_embeds, prompt_masks = encode_prompts(self.tokenizer, self.text_encoder, prompts)
        else:
            prompt_embeds, prompt_masks = run_on_rank_zero(
                group, lambda: encode_prompts(self.tokenizer, self.text_encoder, prompts)
            )
        intervals = [(s.start, s.end) for s in segments]

        # ── stage: media encode (VAE) ─────────────────────────────────────────
        # In staged mode the VAE is released before the backbone loads; in
        # resident mode the resident VAE is reused directly.
        avatar_reference_timeline: tuple[AvatarReferenceChange, ...] = ()
        avatar_ref_latents: dict[int, torch.Tensor] = {}
        if self.resident:
            if self.vae is None:
                self.vae = self.load_vae()
            vae = self.vae
            reset_vae = getattr(vae, "reset_decode_cache", None)
            if callable(reset_vae):
                reset_vae()
        else:
            vae = self.load_vae()
        try:
            if task == "avatar":
                portrait_source = (
                    payload.get("image_data") if payload.get("image_data") is not None else payload["image_path"]
                )
                img_lr = load_image(portrait_source, size=(w, h)).to(self.device)
                img_hr = load_image(portrait_source, size=(2 * w, 2 * h)).to(self.device)
                cond_latent = vae.encode(img_lr, image=True)
                ref_latent = vae.encode(img_hr, image=True)

                # Encode each unique Avatar reference image once on the backbone grid.
                avatar_ref_sources: list = payload.get("avatar_reference_sources", [])
                for ref_idx, ref_src in enumerate(avatar_ref_sources):
                    ref_pixels = load_avatar_reference(ref_src, side).to(self.device)
                    avatar_ref_latents[ref_idx] = vae.encode(ref_pixels, image=True)
                avatar_reference_timeline = tuple(
                    AvatarReferenceChange(float(entry["start"]), tuple(entry["image_indices"]))
                    for entry in payload.get("avatar_reference_timeline", ())
                )

                audio_source = (
                    payload.get("audio_data") if payload.get("audio_data") is not None else payload["audio_path"]
                )
                wave = load_avatar_audio(audio_source)
                samples = round(duration * 48_000)
                if wave.size(-1) < samples:
                    raise ValueError("Audio shorter than requested video duration")
                wave = wave[..., :samples]
                audio_cond = run_on_rank_zero(
                    group,
                    lambda: build_avatar_audio(
                        wave, duration, self.audio_vae, self.speech_encoder, device=self.device
                    ).cpu(),
                ).to(self.device)
                audio_ref = audio_cond[:, :64]
                speech_cond = audio_cond[:, 64:]
                soundtrack = F.pad(wave[0], (2000, 0))  # 1/24 s (1 frame at 24 fps) silent head
            else:
                src = load_video(
                    payload["video_path"],
                    size=(w, h),
                    limit=payload["num_frames"],
                    source_size=payload["source_size"],
                ).to(self.device)
                # The causal VAE decodes a head frame plus groups of four, so the
                # source is padded to (at least 9 frames, then 1+4N) by repeating
                # its last frame; ``num_frames`` crops the padding off the output.
                inference_frames = max(9, num_frames)
                inference_frames += (1 - inference_frames) % 4
                if padding := inference_frames - num_frames:
                    src = torch.cat((src, src[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
                # Each reference covers backbone area at its own aspect ratio, like a
                # source frame. The refiner's 2x canvas belongs to Avatar's HR
                # portrait only: a reference encoded at that size quadruples its
                # token count and pushes the backbone prefill out of distribution.
                ref_sources = (
                    payload["reference_image_data"]
                    if payload.get("reference_image_data") is not None
                    else payload["reference_image_paths"]
                )
                reference_pixels = [
                    load_image(src_ref, size=canvas_size(side, aspect), resample=Image.Resampling.BILINEAR).to(
                        self.device
                    )
                    for src_ref, aspect in zip(ref_sources, payload["reference_aspects"])
                ]
                src_latent = vae.encode(src)
                ref_latents = tuple(vae.encode(pixels, image=True) for pixels in reference_pixels)
                reference = None
        finally:
            if not self.resident:
                del vae
                self.release()

        # ── stage: backbone denoise ──────────────────────────────────────────
        # Avatar refines against the HR portrait from the first window; Editing
        # chains the previous decoded frame, so its reference comes from decode.
        if task == "avatar":
            reference = ref_latent
        if not self.resident or self.backbone is None:
            self.backbone = self.load_backbone()
        try:
            windows = self.run_backbone(
                task=task,
                seed=seed,
                prompt_embeds=prompt_embeds,
                prompt_masks=prompt_masks,
                intervals=intervals,
                duration=duration,
                cond=cond_latent if task == "avatar" else src_latent,
                ref_latents=() if task == "avatar" else ref_latents,
                audio_ref=audio_ref if task == "avatar" else None,
                speech_cond=speech_cond if task == "avatar" else None,
                avatar_reference_timeline=avatar_reference_timeline,
                avatar_ref_latents=avatar_ref_latents,
            )
            windows = [window.cpu() for window in windows]
        finally:
            if not self.resident:
                self.backbone = None
                self.release()

        # ── stage: refiner + causal VAE decode ────────────────────────────────
        output_rank = group.rank == 0
        video_frames = self.refine_and_decode(
            task=task,
            windows=windows,
            reference=reference,
            audio_ref=audio_ref if task == "avatar" else None,
            seed=seed,
            num_frames=num_frames,
            output_rank=output_rank,
        )

        if not output_rank:
            return None, None

        video = torch.cat(video_frames, dim=2)
        mp4_bytes = encode_mp4(
            video,
            fps=24,
            audio=soundtrack if task == "avatar" else None,
            audio_sample_rate=48_000 if task == "avatar" else None,
        )
        sample_rate = 48_000 if task == "avatar" else None
        return mp4_bytes, sample_rate

    def refine_and_decode(
        self,
        *,
        task: str,
        windows: list[torch.Tensor],
        reference: torch.Tensor | None,
        audio_ref: torch.Tensor | None,
        seed: int,
        num_frames: int,
        output_rank: bool,
    ) -> list[torch.Tensor]:
        """Refine and causally decode every backbone window.

        Returns the watermarked frames on the output rank and nothing elsewhere.
        In staged mode, the refiner and VAE load inside the guarded region and
        release afterwards; in resident mode they stay loaded across requests.
        """
        video_frames: list[torch.Tensor] = []
        start = 0
        remaining = num_frames
        try:
            if not self.resident or self.refiner is None:
                self.refiner = self.load_refiner()
            if not self.resident or self.vae is None:
                self.vae = self.load_vae()
            else:
                reset_vae = getattr(self.vae, "reset_decode_cache", None)
                if callable(reset_vae):
                    reset_vae()
            for i, lr in enumerate(windows):
                lr = lr.to(self.device)
                if task == "avatar":
                    a = 8 + 25 * i
                    req = ViduS3AvatarRefinerRequest(
                        video_latent=lr,
                        audio_ref=audio_ref[..., a : a + 25],
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                else:
                    req = ViduS3EditingRefinerRequest(
                        video_latent=lr,
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                z = self.refiner.infer(req)
                frames = self.vae.decode_chunk(z)
                if i + 1 < len(windows):
                    reference = self.vae.encode(frames[:, :, -1:], image=True)
                if output_rank and remaining > 0:
                    n = min(remaining, frames.size(2))
                    video_frames.append(watermark_frames(frames[:, :, :n]).cpu())
                    remaining -= n
                start += lr.size(2)
        finally:
            if not self.resident:
                self.refiner = self.vae = None
                self.release()
        return video_frames

    def run_backbone(
        self,
        *,
        task,
        seed,
        prompt_embeds,
        prompt_masks,
        intervals,
        duration,
        cond,
        ref_latents,
        audio_ref,
        speech_cond,
        avatar_reference_timeline: tuple[AvatarReferenceChange, ...] = (),
        avatar_ref_latents: dict[int, torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        self.backbone.reset()
        outputs: list[torch.Tensor] = []
        ref_map = avatar_ref_latents or {}
        try:
            if task == "avatar":
                n_chunks = 1 + round(duration * 2)
                idx, last_idx = 0, None
                ref_iter = iter(avatar_reference_timeline)
                next_ref = next(ref_iter, None)
                active_refs: tuple[torch.Tensor, ...] = ()
                for i in range(n_chunks):
                    t = max(0.0, (i - 1) * 0.5)
                    while idx + 1 < len(intervals) and intervals[idx + 1][0] <= t:
                        idx += 1
                    supply = last_idx is None or idx != last_idx
                    # Advance reference timeline; keep the same tuple identity between
                    # switches so MoE backbone reuses its cached reference KV.
                    ref_change = None
                    while next_ref is not None and next_ref.start <= t:
                        ref_change = next_ref
                        next_ref = next(ref_iter, None)
                    if ref_change is not None:
                        active_refs = tuple(ref_map[ref_idx] for ref_idx in ref_change.images)
                    req = ViduS3AvatarBackboneRequest(
                        resolution=(cond.shape[-2] * 16, cond.shape[-1] * 16),
                        duration=duration,
                        seed=seed,
                        cond_video_latent=cond,
                        audio_ref=audio_ref,
                        speech_cond=speech_cond,
                        references=active_refs,
                        mode="prefill" if i == 0 else "decode",
                        prompt=prompt_embeds[idx] if supply else None,
                        prompt_mask=prompt_masks[idx] if supply else None,
                        cache_references=True,
                    )
                    outputs.append(self.backbone.infer(req))
                    last_idx = idx
                # Merge head (prefill) + first body chunk.
                if len(outputs) >= 2:
                    outputs = [torch.cat(outputs[:2], dim=2)] + outputs[2:]
            else:
                for i in range(cond.shape[2]):
                    req = ViduS3EditingBackboneRequest(
                        source_latent=cond,
                        reference_latents=ref_latents,
                        seed=seed,
                        mode="prefill" if i == 0 else "decode",
                        prompt=prompt_embeds[0],
                        prompt_mask=prompt_masks[0],
                    )
                    outputs.append(self.backbone.infer(req))
        finally:
            self.backbone.reset()
        return outputs

    # ── real-time streaming (SupportsSamplingStep + SupportsInteractionApply) ──

    def encode_single_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one prompt string into ``(embed, mask)`` for mid-stream updates."""
        if self.text_encoder_sharded:
            embeds, masks = encode_prompts(self.tokenizer, self.text_encoder, [prompt])
        else:
            group = get_world_group()
            embeds, masks = run_on_rank_zero(
                group,
                lambda: encode_prompts(self.tokenizer, self.text_encoder, [prompt]),
            )
        return embeds[0], masks[0]

    def encode_avatar_reference_image(self, image_source: Any, side: float) -> torch.Tensor:
        """Encode one live Avatar reference image onto the backbone latent grid."""
        if self.vae is None:
            self.vae = self.load_vae()
        pixels = load_avatar_reference(image_source, side).to(self.device)
        return self.vae.encode(pixels, image=True)

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        """Return frame/latent counts for the upcoming Avatar streaming chunk."""
        is_first = state.chunk_index == 0
        return ChunkMediaSpec(
            num_media_frames=13 if is_first else 12,
            fps=24.0,
            num_latent_frames=4 if is_first else 3,
        )

    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        """Initialize one stateful Avatar streaming session (prefill chunk 0)."""
        del kwargs
        self.ensure_loaded()
        if self.task != "avatar":
            raise ValueError("Real-time chunked streaming is supported for Vidu S3 Avatar only")

        group = get_world_group()
        synthetic_req = SimpleNamespace(prompts=[state.prompt], sampling_params=state.sampling)
        try:
            payload = run_on_rank_zero(
                group,
                lambda: build_payload(
                    synthetic_req,  # type: ignore[arg-type]
                    self.task,
                    max_num_frames=self.max_num_frames,
                    allow_missing_audio=True,
                ),
                client_error=OmniClientError,
            )
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc

        extra = getattr(state.sampling, "extra_args", {}) or {}
        has_explicit_length = state.sampling.num_frames not in (None, 1) or extra.get("duration") is not None
        has_static_audio = payload.get("audio_data") is not None or payload.get("audio_path") is not None
        if extra.get("open_ended") or (not has_explicit_length and not has_static_audio):
            total_body_chunks: int | None = None
        else:
            total_body_chunks = (payload["num_frames"] - 1) // 12

        side = float(RESOLUTION_PRESETS[payload["resolution"]])
        w, h = canvas_size(side, payload["aspect"])
        duration = (payload["num_frames"] - 1) / 24.0

        # Ensure video components are loaded and caches are clean for this session.
        if self.vae is None:
            self.vae = self.load_vae()
        reset_vae = getattr(self.vae, "reset_decode_cache", None)
        if callable(reset_vae):
            reset_vae()
        if self.backbone is None:
            self.backbone = self.load_backbone()
        if self.refiner is None:
            self.refiner = self.load_refiner()

        # Encode prompt timeline (initial prompt at index 0).
        segments = parse_prompt_timeline(payload["text"], duration=max(1.0, duration + 0.5))
        prompts = [s.prompt for s in segments]
        if self.text_encoder_sharded:
            prompt_embeds, prompt_masks = encode_prompts(self.tokenizer, self.text_encoder, prompts)
        else:
            prompt_embeds, prompt_masks = run_on_rank_zero(
                group,
                lambda: encode_prompts(self.tokenizer, self.text_encoder, prompts),
            )
        intervals = [(s.start, s.end) for s in segments]

        # Encode initial portrait (LR for backbone, 2x HR for refiner) and initial reference timeline.
        portrait_source = payload.get("image_data") if payload.get("image_data") is not None else payload["image_path"]
        img_lr = load_image(portrait_source, size=(w, h)).to(self.device)
        img_hr = load_image(portrait_source, size=(2 * w, 2 * h)).to(self.device)
        cond_latent = self.vae.encode(img_lr, image=True)
        hr_reference = self.vae.encode(img_hr, image=True)

        ref_latents_by_index: dict[int, torch.Tensor] = {}
        for ref_idx, ref_src in enumerate(payload.get("avatar_reference_sources", [])):
            ref_pixels = load_avatar_reference(ref_src, side).to(self.device)
            ref_latents_by_index[ref_idx] = self.vae.encode(ref_pixels, image=True)
        reference_timeline = tuple(
            AvatarReferenceChange(float(entry["start"]), tuple(entry["image_indices"]))
            for entry in payload.get("avatar_reference_timeline", ())
        )
        initial_refs: tuple[torch.Tensor, ...] = ()
        for change in reference_timeline:
            if change.start <= 0.0:
                initial_refs = tuple(ref_latents_by_index[idx] for idx in change.images)

        # Initialize incremental audio encoder & streaming ring buffer.
        audio_buffer = StreamingAudioBuffer()
        if has_static_audio:
            audio_source = payload.get("audio_data") if payload.get("audio_data") is not None else payload["audio_path"]
            wave = load_avatar_audio(audio_source)
            if total_body_chunks is not None:
                samples = total_body_chunks * CHUNK_SAMPLES
                if wave.size(-1) < samples:
                    raise OmniClientError("Audio shorter than requested video duration")
                wave = wave[..., :samples]
            audio_buffer.append_waveform(wave)
            audio_buffer.mark_finished()

        audio_encoder: StreamingAvatarAudioEncoder | None = None
        if group.rank_in_group == 0:
            audio_encoder = StreamingAvatarAudioEncoder(self.audio_vae, self.speech_encoder, device=self.device)

        def _encode_head_cpu() -> tuple[torch.Tensor, torch.Tensor]:
            assert audio_encoder is not None
            a_ref, s_cond = audio_encoder.encode_head()
            return a_ref.cpu(), s_cond.cpu()

        head_audio_cpu, head_speech_cpu = run_on_rank_zero(group, _encode_head_cpu)
        head_audio = head_audio_cpu.to(self.device)
        head_speech = head_speech_cpu.to(self.device)

        # Run Avatar backbone prefill (chunk 0).
        resolution = (int(cond_latent.shape[-2]) * 16, int(cond_latent.shape[-1]) * 16)
        self.backbone.reset()
        prefill_req = ViduS3AvatarBackboneRequest(
            resolution=resolution,
            duration=duration,
            seed=payload["seed"],
            cond_video_latent=cond_latent,
            audio_ref=head_audio,
            speech_cond=head_speech,
            references=initial_refs,
            mode="prefill",
            prompt=prompt_embeds[0],
            prompt_mask=prompt_masks[0],
            cache_references=True,
        )
        head_latent = self.backbone.infer(prefill_req)

        # Background async prompt encoder on single-rank launches; multi-rank encodes
        # synchronously in lockstep at chunk boundaries to keep collectives ordered.
        prompt_updater: AsyncPromptUpdater | None = None
        if group.world_size == 1 and self.tokenizer is not None and self.text_encoder is not None:

            def _encode_local(text_val: str) -> tuple[torch.Tensor, torch.Tensor]:
                embs, msks = encode_prompts(self.tokenizer, self.text_encoder, [text_val])
                return embs[0], msks[0]

            prompt_updater = AsyncPromptUpdater(
                _encode_local,
                prompts[0],
                (prompt_embeds[0], prompt_masks[0]),
            )

        stream_state = ViduS3AvatarStreamState(
            resolution=resolution,
            side=side,
            seed=payload["seed"],
            total_body_chunks=total_body_chunks,
            cond_latent=cond_latent,
            hr_reference=hr_reference,
            audio_encoder=audio_encoder,  # type: ignore[arg-type]
            audio_buffer=audio_buffer,
            active_prompt_embed=prompt_embeds[0],
            active_prompt_mask=prompt_masks[0],
            prompt_updater=prompt_updater,
            head_latent=head_latent,
            active_references=initial_refs,
            reference_timeline=reference_timeline,
            reference_latents_by_index=ref_latents_by_index,
            prompt_timeline_embeds=prompt_embeds,
            prompt_timeline_masks=prompt_masks,
            prompt_timeline_intervals=intervals,
        )
        state.extra[VIDU_S3_STREAM_STATE_KEY] = stream_state
        state.latents = head_latent
        state.prompt_embeds = prompt_embeds[0]
        state.prompt_embeds_mask = prompt_masks[0]
        state.chunk_index = 0
        state.step_in_chunk = 0
        state.chunk_num_steps = 1
        state.total_chunks = total_body_chunks if total_body_chunks is not None else 1
        state.timesteps = torch.arange(state.total_chunks, dtype=torch.long)
        state.step_index = 0
        return state

    def denoise_step(
        self,
        input_batch: InputBatch,
        *,
        states: Sequence[StepRequestState] | None = None,
    ) -> dict[str, Exception | None]:
        """Run one complete 0.5 s Avatar backbone body chunk per active request."""
        del input_batch
        if not states:
            return {}
        group = get_world_group()
        results: dict[str, Exception | None] = {}
        for state in states:
            try:
                stream = state.extra.get(VIDU_S3_STREAM_STATE_KEY)
                if not isinstance(stream, ViduS3AvatarStreamState):
                    raise RuntimeError("Vidu S3 Avatar denoise_step requires prepare_encode first")
                if self.backbone is None:
                    raise RuntimeError("Vidu S3 Avatar backbone is not loaded")

                chunk_t = stream.chunk_index * 0.5

                # Advance offline prompt timeline if multiple segments exist.
                if len(stream.prompt_timeline_intervals) > 1:
                    next_idx = stream.prompt_timeline_idx
                    while (
                        next_idx + 1 < len(stream.prompt_timeline_intervals)
                        and stream.prompt_timeline_intervals[next_idx + 1][0] <= chunk_t
                    ):
                        next_idx += 1
                    if next_idx != stream.prompt_timeline_idx:
                        stream.prompt_timeline_idx = next_idx
                        stream.active_prompt_embed = stream.prompt_timeline_embeds[next_idx]
                        stream.active_prompt_mask = stream.prompt_timeline_masks[next_idx]
                        stream.prompt_dirty = True

                # Advance offline reference timeline while preserving tuple identity between switches.
                if stream.reference_timeline:
                    matching = [
                        c
                        for c in stream.reference_timeline
                        if (stream.chunk_index > 0 and (stream.chunk_index - 1) * 0.5 < c.start <= chunk_t)
                    ]
                    if matching:
                        latest = matching[-1]
                        stream.active_references = tuple(
                            stream.reference_latents_by_index[idx] for idx in latest.images
                        )

                # Poll async prompt encoder if an encoding finished between boundaries.
                if stream.prompt_updater is not None:
                    _, encoding, _ = stream.prompt_updater.poll()
                    if encoding is not None:
                        stream.active_prompt_embed, stream.active_prompt_mask = encoding
                        stream.prompt_dirty = True

                # Pop one 0.5 s audio chunk (rank 0 owns audio buffer/encoder and broadcasts).
                def _pop_and_encode_audio() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    wave = stream.audio_buffer.pop_chunk(pad_silence_if_empty=True)
                    if wave is None:
                        wave = torch.zeros((1, 2, CHUNK_SAMPLES), dtype=torch.float32)
                    a_ref, s_cond = stream.audio_encoder.encode_body_chunk(wave)
                    return a_ref.cpu(), s_cond.cpu(), wave[0].cpu()

                audio_ref_cpu, speech_cond_cpu, mux_audio = run_on_rank_zero(group, _pop_and_encode_audio)
                audio_ref = audio_ref_cpu.to(self.device)
                speech_cond = speech_cond_cpu.to(self.device)

                supply_prompt = stream.prompt_dirty
                stream.prompt_dirty = False

                req = ViduS3AvatarBackboneRequest(
                    resolution=stream.resolution,
                    seed=stream.seed,
                    audio_ref=audio_ref,
                    speech_cond=speech_cond,
                    references=stream.active_references,
                    mode="decode",
                    prompt=stream.active_prompt_embed if supply_prompt else None,
                    prompt_mask=stream.active_prompt_mask if supply_prompt else None,
                    cache_references=True,
                )
                body_latent = self.backbone.infer(req)

                is_first = stream.head_latent is not None
                if stream.head_latent is not None:
                    window = torch.cat((stream.head_latent, body_latent), dim=2)
                    stream.head_latent = None
                else:
                    window = body_latent

                stream.pending_window_latent = window
                stream.pending_audio_ref = audio_ref
                stream.pending_mux_audio = mux_audio
                stream.pending_is_first = is_first

                state.latents = window
                state.step_in_chunk += 1
                state.step_index += 1
                results[state.request_id] = None
            except Exception as exc:
                results[state.request_id] = exc
        return results

    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        """Refine and causally decode the latest 0.5 s Avatar chunk."""
        del kwargs
        stream = state.extra.get(VIDU_S3_STREAM_STATE_KEY)
        if not isinstance(stream, ViduS3AvatarStreamState):
            raise RuntimeError("Vidu S3 Avatar post_decode requires an active streaming session")
        if self.refiner is None or self.vae is None:
            raise RuntimeError("Vidu S3 Avatar refiner and VAE must be loaded before post_decode")
        if stream.pending_window_latent is None or stream.pending_audio_ref is None or stream.pending_mux_audio is None:
            raise RuntimeError("Vidu S3 Avatar post_decode called without a denoised chunk")

        window = stream.pending_window_latent
        audio_ref = stream.pending_audio_ref
        mux_audio = stream.pending_mux_audio
        is_first = stream.pending_is_first
        stream.pending_window_latent = None
        stream.pending_audio_ref = None
        stream.pending_mux_audio = None
        stream.pending_is_first = False

        refiner_req = ViduS3AvatarRefinerRequest(
            video_latent=window.to(self.device),
            audio_ref=audio_ref.to(self.device),
            reference_latent=stream.hr_reference,
            latent_start=stream.latent_start,
            seed=stream.seed,
        )
        refined = self.refiner.infer(refiner_req)
        frames = self.vae.decode_chunk(refined)
        # Update rolling HR reference BEFORE watermarking so the stamp never feeds back.
        stream.hr_reference = self.vae.encode(frames[:, :, -1:], image=True)
        stream.latent_start += int(window.shape[2])
        stream.chunk_index += 1

        state.chunk_index += 1
        state.step_in_chunk = 0
        if stream.total_body_chunks is None:
            if stream.audio_buffer.finished and stream.audio_buffer.buffered_samples == 0:
                state.total_chunks = state.chunk_index
            else:
                state.total_chunks = state.chunk_index + 1
                state.timesteps = torch.arange(state.total_chunks, dtype=torch.long)

        output_rank = get_world_group().rank == 0
        if not output_rank:
            return DiffusionOutput(output=None, post_process_func=vidu_s3_post_process)

        watermarked = watermark_frames(frames)
        frames_uint8 = watermarked[0].permute(1, 2, 3, 0).clamp(-1.0, 1.0).mul(127.5).add(127.5).byte().cpu().numpy()
        wave = F.pad(mux_audio, (MUX_LEAD_SAMPLES, 0)) if is_first else mux_audio
        payload = {
            "video": [frames_uint8],
            "audio": [wave.cpu().float().numpy()],
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "fps": 24,
        }
        return DiffusionOutput(output=payload, post_process_func=vidu_s3_post_process)

    def release_step_request(self, state: StepRequestState) -> None:
        """Release per-session streaming resources and clear KV/VAE caches."""
        stream = state.extra.pop(VIDU_S3_STREAM_STATE_KEY, None)
        if isinstance(stream, ViduS3AvatarStreamState):
            stream.close()
        if self.backbone is not None:
            self.backbone.reset()
        if self.vae is not None:
            reset_vae = getattr(self.vae, "reset_decode_cache", None)
            if callable(reset_vae):
                reset_vae()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def validate_configuration(od_config: OmniDiffusionConfig) -> None:
    if od_config.dtype != torch.bfloat16:
        raise ValueError("Vidu S3 requires BF16")
    if od_config.task_type not in (None, "avatar", "editing"):
        raise ValueError("Vidu S3 task_type must be 'avatar' or 'editing'")
    cfg = getattr(od_config, "model_config", None) or {}
    variant_str = str(cfg.get("model_variant", "avatar-pro"))
    resolved_task = od_config.task_type or variant_str.split("-", 1)[0]
    unsupported = {
        "step execution (editing)": resolved_task == "editing"
        and (od_config.step_execution or od_config.streaming_output),
        "batching (max_num_seqs > 1)": od_config.max_num_seqs != 1,
        "LoRA": od_config.lora_path is not None,
        "CFG batching": od_config.enable_cfg_batching,
        "graph compilation": not od_config.enforce_eager or od_config.diffusion_use_graph,
    }
    if bad := [k for k, v in unsupported.items() if v]:
        raise ValueError(f"Vidu S3 does not support: {', '.join(bad)}")


def resolve_model_root(model: str, revision: str | None, model_variant: str) -> Path:
    """Return the snapshot root, fetching what *model_variant* needs from the Hub.

    A local directory is used as it is. Otherwise *model* names a Hub repository,
    and only the requested variant's partition, its refiner and the shared
    decoder are downloaded; the four partitions total hundreds of gibibytes.
    """
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    task = model_variant.split("-", 1)[0]
    patterns = ["model_index.json", "lightvae/*", f"{model_variant}/*", f"refiner/{task}/*"]
    if task == "avatar":
        patterns.append("audio_vae/*")
    return Path(
        download_weights_from_hf_specific(
            model,
            cache_dir=None,
            allow_patterns=patterns,
            revision=revision,
            require_all=True,
        )
    )


def validate_parallelism(od_config: OmniDiffusionConfig, variant: str) -> None:
    """Reject a launch whose world group is not the group this variant shards over.

    Every request spreads one clip across all ranks: Mini over the sequence
    group, Pro over the tensor-parallel group. A launch that adds another axis
    (TP beside Ulysses, CFG, pipeline or data parallelism) leaves those groups
    smaller than the world, so ranks would shard over a group the pipeline does
    not use and the backbone would reject the size mid-request.
    """
    parallel = od_config.parallel_config
    if variant == "pro":
        if parallel.tensor_parallel_size != 4 or parallel.world_size != 4:
            raise ValueError(
                "Vidu S3 Pro shards a request over its tensor-parallel group: run it with "
                f"tensor_parallel_size=4 on 4 GPUs, got tensor_parallel_size="
                f"{parallel.tensor_parallel_size} over {parallel.world_size} GPUs"
            )
        return
    if parallel.world_size != parallel.sequence_parallel_size:
        raise ValueError(
            "Vidu S3 Mini shards a request over its sequence-parallel group: keep tensor_parallel_size, "
            "pipeline_parallel_size, cfg_parallel_size and data_parallel_size at 1 and pass every GPU "
            f"to ulysses_degree, got a sequence group of {parallel.sequence_parallel_size} over "
            f"{parallel.world_size} GPUs"
        )
    if parallel.ring_degree != 1 or parallel.allgather_degree != 1:
        raise ValueError("Vidu S3 Mini supports ulysses_degree only: leave ring_degree and allgather_degree at 1")
    if parallel.ulysses_degree not in (1, 2, 4):
        raise ValueError(f"Vidu S3 Mini supports ulysses_degree 1, 2 or 4, got {parallel.ulysses_degree}")


def _dedupe_avatar_reference_timeline(
    changes: tuple[AvatarReferenceChange, ...],
    side: float,
) -> tuple[list, list[dict]]:
    """Deduplicate Avatar reference images across timeline entries and validate each."""
    sources: list = []
    key_to_idx: dict[object, int] = {}
    indexed_timeline: list[dict] = []
    for change in changes:
        indices: list[int] = []
        for image in change.images:
            key: object = ("path", str(image)) if isinstance(image, (str, Path)) else ("pil", id(image))
            if key not in key_to_idx:
                try:
                    ref_w, ref_h = image_size(image, "Avatar reference")
                except ValueError as exc:
                    raise OmniClientError(str(exc)) from exc
                cw, ch = canvas_size(side, ref_w / ref_h)
                if cw * ch > 2 * side * side:
                    raise OmniClientError(f"Avatar reference image aspect ratio cannot fit the Backbone grid: {image}")
                key_to_idx[key] = len(sources)
                sources.append(image)
            indices.append(key_to_idx[key])
        indexed_timeline.append({"start": change.start, "image_indices": tuple(indices)})
    return sources, indexed_timeline


def _timeline_guides_to_reference_changes(
    guides: list[dict],
    duration: float,
) -> tuple[AvatarReferenceChange, ...]:
    """Convert OpenAI ``multi_modal_data['timeline_guides']`` entries into Avatar reference changes.

    Each guide carries ``{"frame_index": int, "image": PIL.Image | Path | str, ...}``.
    Guides at the same ``frame_index`` are grouped into one reference set (up to 3 images).
    """
    grouped: dict[int, list] = {}
    for idx, guide in enumerate(guides):
        if not isinstance(guide, dict) or "frame_index" not in guide:
            raise OmniClientError(f"timeline_guides[{idx}] requires frame_index")
        frame_index = guide["frame_index"]
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise OmniClientError(f"Vidu S3 Avatar timeline_guides[{idx}].frame_index must be a nonnegative integer")
        if guide.get("video") is not None:
            raise OmniClientError("Vidu S3 Avatar timeline_guides supports image guides only, not video")
        image = guide.get("image")
        if image is None:
            continue
        bucket = grouped.setdefault(frame_index, [])
        if len(bucket) >= 3:
            raise OmniClientError(f"Vidu S3 Avatar supports at most 3 reference images at frame_index={frame_index}")
        bucket.append(image)
    raw_items = [{"start": frame_idx / 24.0, "images": imgs} for frame_idx, imgs in sorted(grouped.items())]
    try:
        return parse_avatar_reference_timeline(raw_items, duration)
    except (OSError, ValueError) as exc:
        raise OmniClientError(str(exc)) from exc


def build_payload(
    request: DiffusionRequestBatch,
    task: str,
    *,
    max_num_frames: int = DEFAULT_MAX_AVATAR_FRAMES,
    allow_missing_audio: bool = False,
) -> dict:
    if len(request.prompts) != 1:
        raise OmniClientError("Vidu S3 supports one request at a time")
    prompt_obj = request.prompts[0]
    text: str = prompt_obj if isinstance(prompt_obj, str) else (prompt_obj.get("prompt") or "")
    if not text.strip():
        raise OmniClientError("Vidu S3 requires a non-empty text prompt")
    mm_data: dict = (prompt_obj.get("multi_modal_data") or {}) if isinstance(prompt_obj, dict) else {}
    sp = request.sampling_params
    if sp.num_outputs_per_prompt != 1:
        raise OmniClientError("Vidu S3 supports one output per request")
    if sp.fps not in (None, 24) or sp.frame_rate not in (None, 24):
        raise OmniClientError("Vidu S3 runs at 24 FPS")
    if sp.watermarking is False:
        raise OmniClientError("Vidu S3 requires the AI-generated watermark")

    extra = getattr(sp, "extra_args", {}) or {}
    seed = sp.seed if sp.seed is not None else 42
    if task == "avatar":
        # The framework's image-model default is one frame. Treat it as unset
        # here because Avatar requires the initial portrait plus body chunks.
        if sp.num_frames not in (None, 1):
            num_frames = sp.num_frames
        elif extra.get("duration") is not None:
            try:
                num_frames = frames_for_duration(extra["duration"])
            except ValueError as exc:
                raise OmniClientError(str(exc)) from exc
        else:
            num_frames = 25
    else:
        num_frames = sp.num_frames or 1
    resolution = str(extra.get("backbone_resolution", "512"))
    if resolution not in RESOLUTION_PRESETS:
        raise OmniClientError(
            f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
        )

    if task == "avatar":
        if not 25 <= num_frames <= max_num_frames:
            if max_num_frames == DEFAULT_MAX_AVATAR_FRAMES:
                raise OmniClientError("Avatar: 25..1441 frames (1..60 s plus reference frame)")
            raise OmniClientError(
                f"Avatar: 25..{max_num_frames} frames (1..{(max_num_frames - 1) / 24:.1f} s plus reference frame)"
            )
        if (num_frames - 1) % 12:
            raise OmniClientError("Avatar num_frames must be 1 + 12*N at 24 FPS")

        # Portrait image: standard multi_modal_data["image"] takes precedence over extra_args.image_path.
        mm_image = mm_data.get("image")
        mm_extra_refs: list = []
        image_data = None
        image_path_str: str | None = None
        if mm_image is not None:
            if isinstance(mm_image, (list, tuple)):
                if not mm_image:
                    raise OmniClientError("Avatar requires a portrait image")
                portrait_item = mm_image[0]
                mm_extra_refs = list(mm_image[1:])
            else:
                portrait_item = mm_image
            if isinstance(portrait_item, Image.Image):
                image_data = portrait_item.copy()
                width, height = image_size(image_data, "Avatar portrait")
            else:
                image_path = Path(portrait_item).resolve()
                width, height = image_size(image_path, "Avatar portrait")
                image_path_str = str(image_path)
        else:
            if not extra.get("image_path"):
                raise OmniClientError("Avatar requires extra_args.image_path")
            image_path = Path(extra["image_path"]).resolve()
            width, height = image_size(image_path, "Avatar portrait")
            image_path_str = str(image_path)

        # Driving audio: standard multi_modal_data["audio"] takes precedence over extra_args.audio_path.
        mm_audio = mm_data.get("audio")
        audio_data = None
        audio_path_str: str | None = None
        if mm_audio is not None:
            if isinstance(mm_audio, list):
                if len(mm_audio) != 1:
                    raise OmniClientError("Avatar requires exactly one driving audio track")
                mm_audio = mm_audio[0]
            if isinstance(mm_audio, (str, Path)):
                audio_path_str = str(Path(mm_audio).resolve())
            else:
                audio_data = mm_audio
        elif extra.get("audio_path"):
            audio_path_str = str(Path(extra["audio_path"]).resolve())
        elif not allow_missing_audio:
            raise OmniClientError("Avatar requires extra_args.audio_path")

        duration = (num_frames - 1) / 24.0
        side = float(RESOLUTION_PRESETS[resolution])

        ref_timeline_input = extra.get("reference_timeline")
        static_refs = extra.get("reference_image_paths")
        timeline_guides = mm_data.get("timeline_guides")
        if ref_timeline_input is not None and static_refs:
            raise OmniClientError("Avatar accepts either reference_timeline or reference_image_paths, not both")
        if ref_timeline_input is not None:
            try:
                changes = parse_avatar_reference_timeline(ref_timeline_input, duration)
            except (OSError, ValueError) as exc:
                raise OmniClientError(str(exc)) from exc
        elif timeline_guides:
            changes = _timeline_guides_to_reference_changes(timeline_guides, duration)
        elif static_refs:
            try:
                changes = parse_avatar_reference_timeline([{"start": 0.0, "images": list(static_refs)}], duration)
            except (OSError, ValueError) as exc:
                raise OmniClientError(str(exc)) from exc
        elif mm_extra_refs:
            try:
                changes = parse_avatar_reference_timeline([{"start": 0.0, "images": mm_extra_refs}], duration)
            except (OSError, ValueError) as exc:
                raise OmniClientError(str(exc)) from exc
        else:
            changes = ()
        avatar_reference_sources, avatar_reference_timeline = _dedupe_avatar_reference_timeline(changes, side)
        payload: dict = {
            "task": "avatar",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "image_path": image_path_str,
            "image_data": image_data,
            "audio_path": audio_path_str,
            "audio_data": audio_data,
            "avatar_reference_sources": avatar_reference_sources,
            "avatar_reference_timeline": avatar_reference_timeline,
        }
        return payload
    else:
        mm_video = mm_data.get("video")
        if mm_video is not None and isinstance(mm_video, (str, Path)):
            video_path = Path(mm_video).resolve()
        elif extra.get("video_path"):
            video_path = Path(extra["video_path"]).resolve()
        else:
            raise OmniClientError("Editing requires extra_args.video_path")

        mm_refs = mm_data.get("image")
        if mm_refs is not None:
            refs_list = list(mm_refs) if isinstance(mm_refs, (list, tuple)) else [mm_refs]
        else:
            refs_list = list(extra.get("reference_image_paths", []))
        if not 1 <= len(refs_list) <= 2:
            raise OmniClientError("Editing requires 1 or 2 reference_image_paths")

        reference_paths: list[str] = []
        reference_data: list = []
        has_pil_refs = any(isinstance(item, Image.Image) for item in refs_list)
        reference_aspects = []
        for item in refs_list:
            if isinstance(item, Image.Image):
                ref_img = item.copy()
                ref_width, ref_height = image_size(ref_img, "Editing reference")
                reference_data.append(ref_img)
            else:
                path = Path(item).resolve()
                ref_width, ref_height = image_size(path, "Editing reference")
                reference_paths.append(str(path))
                reference_data.append(str(path))
            reference_aspects.append(ref_width / ref_height)
        # num_frames above 1 edits that many leading source frames; the default edits the whole source.
        width, height, num_frames = probe_editing_source(video_path, num_frames if num_frames > 1 else None)
        return {
            "task": "editing",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "video_path": str(video_path),
            "source_size": (width, height),
            "reference_image_paths": reference_paths,
            "reference_image_data": reference_data if has_pil_refs else None,
            "reference_aspects": reference_aspects,
        }


def run_on_rank_zero(group, callback, *, client_error: type[Exception] | None = None):
    """Run ``callback`` on rank 0 only and broadcast its CPU result to every rank.

    A failure on rank 0 reaches the other ranks instead of leaving them waiting
    in the broadcast: rank 0 always re-raises the original, and the other ranks
    raise ``client_error`` when the caller names one, else a ``RuntimeError``.
    """
    if group.world_size == 1:
        return callback()
    result = None
    if group.rank_in_group == 0:
        try:
            result = callback()
        except Exception as exc:
            group.broadcast_object((None, f"{type(exc).__name__}: {exc}"), src=0)
            raise
    result, error = group.broadcast_object((result, None), src=0)
    if error is not None:
        raise (client_error or RuntimeError)(error)
    return result


def text_encoder_path(model_root: Path) -> str:
    """Return the snapshot's T5Gemma directory, or the downloaded Hugging Face snapshot."""
    local = model_root / "local" / "text_encoder"
    if local.is_dir():
        return str(local)
    return download_weights_from_hf_specific(
        HF_TEXT_ENCODER,
        cache_dir=None,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
        require_all=True,
    )


@torch.inference_mode()
def load_t5gemma_weights(model: nn.Module, path: str) -> None:
    """Stream T5Gemma weights from safetensors shards into *model*.

    Uses ``T5GemmaEncoderModelTP.load_weights`` which handles the
    QKV/gate_up merging and ``encoder.*`` prefix stripping.
    """
    import glob

    from safetensors import safe_open

    # Locate all safetensors shards in the checkpoint directory.
    shard_glob = os.path.join(path, "*.safetensors")
    shards = sorted(glob.glob(shard_glob))
    if not shards:
        raise FileNotFoundError(f"No safetensors found at {path}")

    def iter_weights():
        for shard in shards:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key).to(torch.bfloat16)

    model.load_weights(iter_weights())


@torch.inference_mode()
def encode_prompts(
    tokenizer,
    text_encoder: nn.Module,
    prompts: list[str],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Tokenise and T5Gemma-encode *prompts*; returns per-prompt (embed, mask)."""
    tokens = tokenizer(
        prompts,
        padding=len(prompts) > 1,
        truncation=True,
        max_length=MAX_TEXT_TOKENS,
        return_tensors="pt",
    )
    device = next(text_encoder.parameters()).device
    tokens = {k: v.to(device) for k, v in tokens.items()}
    hidden = text_encoder(
        input_ids=tokens["input_ids"],
        attention_mask=tokens["attention_mask"],
    ).cpu()  # T5GemmaEncoderModelTP returns last_hidden_state directly
    lengths = tokens["attention_mask"].sum(1).tolist()
    embeds = [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)]
    masks = [tokens["attention_mask"][i : i + 1, :n].cpu() for i, n in enumerate(lengths)]
    return embeds, masks


def encode_mp4(
    video: torch.Tensor,
    fps: int = 24,
    audio: torch.Tensor | None = None,
    audio_sample_rate: int | None = None,
) -> bytes:
    """Encode ``[1, 3, F, H, W]`` float32 ``[-1, 1]`` video to MP4 bytes.

    Reuses :func:`vllm_omni.diffusion.utils.media_utils.mux_video_audio_bytes`,
    the shared H.264 muxer used by the OpenAI video endpoints.  When ``audio``
    is given (Avatar output) the AAC track is muxed into the same container.
    """
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

    frames = video[0].permute(1, 2, 3, 0).clamp(-1.0, 1.0).mul(127.5).add(127.5).byte().cpu().numpy()
    waveform = audio.cpu().float().numpy() if audio is not None else None
    return mux_video_audio_bytes(
        frames,
        waveform,
        fps=fps,
        audio_sample_rate=audio_sample_rate or 48_000,
        crf="18",
    )
