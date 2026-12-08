# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Mid-stream interaction handlers for Vidu S3 Avatar real-time sessions.

Registered under ``STRUCTURED_HANDLER_REGISTRY["ViduS3Pipeline"]`` for:

* ``prompt`` — asynchronous T5Gemma prompt updates with LRU caching.
* ``reference`` — live ``prepare`` / ``batch`` / ``discard`` reference image
  management (0–3 active references applied atomically at chunk boundaries).
* ``audio`` — incremental PCM16 audio chunk ingestion, instant ``interrupt``
  queue flush, and ``finish`` end-of-stream marker.
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pybase64
from PIL import Image
from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler
from vllm_omni.diffusion.interaction.types import (
    InteractionChunkMetadata,
    InteractionPayload,
    InteractionSession,
)
from vllm_omni.diffusion.worker.utils import StepRequestState

from .streaming import ViduS3AvatarStreamState

VIDU_S3_STREAM_STATE_KEY = "vidu_s3_stream"


def _get_stream_state(state: StepRequestState) -> ViduS3AvatarStreamState:
    stream = state.extra.get(VIDU_S3_STREAM_STATE_KEY)
    if not isinstance(stream, ViduS3AvatarStreamState):
        raise RuntimeError("Vidu S3 Avatar interaction requires an initialized streaming session")
    return stream


def _decode_image_payload(raw: object) -> Image.Image | Path:
    """Decode a base64 data URI / raw base64 string or local file path into an image source."""
    if isinstance(raw, Image.Image):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("reference image must be a non-empty base64 string or file path")
    value = raw.strip()
    if value.startswith("data:"):
        _, _, b64_part = value.partition(",")
        decoded = pybase64.b64decode(b64_part)
        with Image.open(io.BytesIO(decoded)) as img:
            return img.convert("RGB")
    path = Path(value)
    if path.is_file():
        return path
    try:
        decoded = pybase64.b64decode(value)
        with Image.open(io.BytesIO(decoded)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid reference image payload (not a readable file or valid base64 image): {exc}") from exc


# ---------------------------------------------------------------------------
# Prompt interaction handler
# ---------------------------------------------------------------------------


@dataclass
class ViduS3PromptSession(InteractionSession):
    pending: tuple[str, str] | None = None
    coalesced_event_ids: list[str] = field(default_factory=list)


class ViduS3PromptInteractionHandler(InteractionHandler):
    """Chunk-boundary prompt switcher backed by :class:`AsyncPromptUpdater`."""

    modality: ClassVar[str] = "prompt"
    needs_chunk_media: ClassVar[bool] = False
    lazy_initialize_session: ClassVar[bool] = True

    def __init__(self, pipeline: Any | None = None) -> None:
        self._pipeline = pipeline

    @classmethod
    @override
    def from_pipeline(cls, pipeline: object) -> ViduS3PromptInteractionHandler:
        return cls(pipeline=pipeline)

    @override
    def validate_payload(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del state, event_id, transition_chunks
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Vidu S3 prompt interaction requires a non-empty string 'prompt'")

    @override
    def enqueue(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del received_at
        self.validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)
        prompt = str(payload["prompt"]).strip()
        stream = _get_stream_state(state)
        session = state.interaction_sessions.setdefault("prompt", ViduS3PromptSession())
        assert isinstance(session, ViduS3PromptSession)
        with session.lock:
            if session.pending is not None:
                session.coalesced_event_ids.append(session.pending[0])
            session.pending = (event_id, prompt)
            if stream.prompt_updater is not None:
                stream.prompt_updater.submit(event_id, prompt)

    @override
    def apply_at_chunk_boundary(
        self,
        state: StepRequestState,
        *,
        boundary_at: float,
        chunk_index: int | None = None,
        num_media_frames: int | None = None,
        fps: float | None = None,
        num_latent_frames: int | None = None,
    ) -> InteractionChunkMetadata | None:
        del chunk_index, num_media_frames, fps, num_latent_frames
        session = state.interaction_sessions.get("prompt")
        if not isinstance(session, ViduS3PromptSession):
            return None
        stream = _get_stream_state(state)
        with session.lock:
            session.last_boundary_at = boundary_at
            coalesced = list(session.coalesced_event_ids)
            session.coalesced_event_ids.clear()
            started: list[str] = []
            completed: list[str] = []

            if stream.prompt_updater is not None:
                applied_id, encoding, failed_id = stream.prompt_updater.poll()
                if failed_id is not None:
                    if session.pending is not None and session.pending[0] == failed_id:
                        session.pending = None
                if applied_id is not None:
                    if encoding is not None:
                        stream.active_prompt_embed, stream.active_prompt_mask = encoding
                        stream.prompt_dirty = True
                    if session.pending is not None and session.pending[0] == applied_id:
                        session.pending = None
                    started.append(applied_id)
                    completed.append(applied_id)
            elif session.pending is not None:
                event_id, prompt = session.pending
                session.pending = None
                if self._pipeline is None or not hasattr(self._pipeline, "encode_single_prompt"):
                    raise RuntimeError("Vidu S3 prompt handler requires pipeline.encode_single_prompt")
                embed, mask = self._pipeline.encode_single_prompt(prompt)
                stream.active_prompt_embed = embed
                stream.active_prompt_mask = mask
                stream.prompt_dirty = True
                started.append(event_id)
                completed.append(event_id)

            if not started and not coalesced:
                return None
            return InteractionChunkMetadata(
                started_event_ids=started,
                active_event_ids=started,
                completed_event_ids=completed,
                coalesced_event_ids=coalesced,
            )


# ---------------------------------------------------------------------------
# Reference image interaction handler (prepare / batch / discard)
# ---------------------------------------------------------------------------


@dataclass
class ViduS3ReferenceSession(InteractionSession):
    commands: deque[tuple[str, dict[str, Any]]] = field(default_factory=deque)


class ViduS3ReferenceInteractionHandler(InteractionHandler):
    """Handles mid-stream ``prepare``, ``batch``, and ``discard`` reference updates."""

    modality: ClassVar[str] = "reference"
    needs_chunk_media: ClassVar[bool] = False
    lazy_initialize_session: ClassVar[bool] = True

    def __init__(self, pipeline: Any | None = None) -> None:
        self._pipeline = pipeline

    @classmethod
    @override
    def from_pipeline(cls, pipeline: object) -> ViduS3ReferenceInteractionHandler:
        return cls(pipeline=pipeline)

    @override
    def validate_payload(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del state, event_id, transition_chunks
        action = str(payload.get("action", "batch")).lower()
        if action not in ("prepare", "batch", "discard"):
            raise ValueError(f"Vidu S3 reference action must be prepare, batch, or discard; got {action!r}")
        if action == "prepare":
            ref_id = payload.get("reference_id")
            if not isinstance(ref_id, str) or not ref_id.strip():
                raise ValueError("reference prepare requires a non-empty 'reference_id'")
            if payload.get("image") is None and payload.get("image_b64") is None and payload.get("image_path") is None:
                raise ValueError("reference prepare requires 'image', 'image_b64', or 'image_path'")
        elif action == "discard":
            ref_id = payload.get("reference_id")
            if not isinstance(ref_id, str) or not ref_id.strip():
                raise ValueError("reference discard requires a non-empty 'reference_id'")
        else:
            active_ids = payload.get("active_reference_ids")
            if active_ids is None:
                raise ValueError("reference batch requires 'active_reference_ids' list (0..3 items)")
            if not isinstance(active_ids, (list, tuple)) or len(active_ids) > 3:
                raise ValueError("reference batch accepts 0 to 3 'active_reference_ids'")
            if any(not isinstance(item, str) or not item.strip() for item in active_ids):
                raise ValueError("reference batch 'active_reference_ids' entries must be non-empty strings")
            images = payload.get("images")
            if images is not None and not isinstance(images, dict):
                raise ValueError("reference batch 'images' must be a dict mapping reference_id -> image")

    @override
    def enqueue(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del received_at
        self.validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)
        session = state.interaction_sessions.setdefault("reference", ViduS3ReferenceSession())
        assert isinstance(session, ViduS3ReferenceSession)
        with session.lock:
            session.commands.append((event_id, dict(payload)))

    @override
    def apply_at_chunk_boundary(
        self,
        state: StepRequestState,
        *,
        boundary_at: float,
        chunk_index: int | None = None,
        num_media_frames: int | None = None,
        fps: float | None = None,
        num_latent_frames: int | None = None,
    ) -> InteractionChunkMetadata | None:
        del chunk_index, num_media_frames, fps, num_latent_frames
        session = state.interaction_sessions.get("reference")
        if not isinstance(session, ViduS3ReferenceSession):
            return None
        stream = _get_stream_state(state)
        with session.lock:
            session.last_boundary_at = boundary_at
            if not session.commands:
                return None
            pending = list(session.commands)
            session.commands.clear()

        if self._pipeline is None or not hasattr(self._pipeline, "encode_avatar_reference_image"):
            raise RuntimeError("Vidu S3 reference handler requires pipeline.encode_avatar_reference_image")

        applied_ids: list[str] = []
        for event_id, cmd in pending:
            action = str(cmd.get("action", "batch")).lower()
            if action == "prepare":
                ref_id = str(cmd["reference_id"]).strip()
                raw_img = cmd.get("image") or cmd.get("image_b64") or cmd.get("image_path")
                img_source = _decode_image_payload(raw_img)
                latent = self._pipeline.encode_avatar_reference_image(img_source, stream.side)
                stream.remember_prepared_reference(ref_id, latent)
                applied_ids.append(event_id)
            elif action == "discard":
                ref_id = str(cmd["reference_id"]).strip()
                stream.prepared_references.pop(ref_id, None)
                applied_ids.append(event_id)
            else:
                images = cmd.get("images") or {}
                for ref_id, raw_img in images.items():
                    img_source = _decode_image_payload(raw_img)
                    latent = self._pipeline.encode_avatar_reference_image(img_source, stream.side)
                    stream.remember_prepared_reference(str(ref_id), latent)
                active_ids = [str(item) for item in cmd["active_reference_ids"]]
                missing = [ref_id for ref_id in active_ids if ref_id not in stream.prepared_references]
                if missing:
                    raise ValueError(f"reference batch references unknown IDs: {missing}")
                stream.active_references = tuple(stream.prepared_references[ref_id] for ref_id in active_ids)
                applied_ids.append(event_id)

        return InteractionChunkMetadata(
            started_event_ids=applied_ids,
            active_event_ids=applied_ids,
            completed_event_ids=applied_ids,
        )


# ---------------------------------------------------------------------------
# Audio interaction handler (append PCM / interrupt / finish)
# ---------------------------------------------------------------------------


@dataclass
class ViduS3AudioSession(InteractionSession):
    commands: deque[tuple[str, dict[str, Any]]] = field(default_factory=deque)


class ViduS3AudioInteractionHandler(InteractionHandler):
    """Handles mid-stream PCM audio chunks, ``interrupt`` flushes, and ``finish``."""

    modality: ClassVar[str] = "audio"
    needs_chunk_media: ClassVar[bool] = False
    lazy_initialize_session: ClassVar[bool] = True

    @override
    def validate_payload(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del state, event_id, transition_chunks
        action = str(payload.get("action", "append")).lower()
        if action not in ("append", "interrupt", "finish"):
            raise ValueError(f"Vidu S3 audio action must be append, interrupt, or finish; got {action!r}")
        if action == "append":
            pcm_b64 = payload.get("pcm_b64")
            if not isinstance(pcm_b64, str) or not pcm_b64.strip():
                raise ValueError("audio append requires a non-empty base64 'pcm_b64' string")
            sr = payload.get("sample_rate", 24_000)
            if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
                raise ValueError(f"audio sample_rate must be a positive integer, got {sr!r}")
            ch = payload.get("channels", 1)
            if isinstance(ch, bool) or ch not in (1, 2):
                raise ValueError(f"audio channels must be 1 or 2, got {ch!r}")

    @override
    def enqueue(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del received_at
        self.validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)
        session = state.interaction_sessions.setdefault("audio", ViduS3AudioSession())
        assert isinstance(session, ViduS3AudioSession)
        with session.lock:
            session.commands.append((event_id, dict(payload)))

    @override
    def apply_at_chunk_boundary(
        self,
        state: StepRequestState,
        *,
        boundary_at: float,
        chunk_index: int | None = None,
        num_media_frames: int | None = None,
        fps: float | None = None,
        num_latent_frames: int | None = None,
    ) -> InteractionChunkMetadata | None:
        del chunk_index, num_media_frames, fps, num_latent_frames
        session = state.interaction_sessions.get("audio")
        if not isinstance(session, ViduS3AudioSession):
            return None
        stream = _get_stream_state(state)
        with session.lock:
            session.last_boundary_at = boundary_at
            if not session.commands:
                return None
            pending = list(session.commands)
            session.commands.clear()

        applied_ids: list[str] = []
        for event_id, cmd in pending:
            action = str(cmd.get("action", "append")).lower()
            if action == "interrupt":
                stream.audio_buffer.interrupt()
            elif action == "finish":
                stream.audio_buffer.mark_finished()
            else:
                pcm_bytes = pybase64.b64decode(str(cmd["pcm_b64"]))
                sr = int(cmd.get("sample_rate", 24_000))
                channels = int(cmd.get("channels", 1))
                stream.audio_buffer.append_pcm16(pcm_bytes, sample_rate=sr, channels=channels)
            applied_ids.append(event_id)

        return InteractionChunkMetadata(
            started_event_ids=applied_ids,
            active_event_ids=applied_ids,
            completed_event_ids=applied_ids,
        )


__all__ = [
    "VIDU_S3_STREAM_STATE_KEY",
    "ViduS3AudioInteractionHandler",
    "ViduS3PromptInteractionHandler",
    "ViduS3ReferenceInteractionHandler",
]
