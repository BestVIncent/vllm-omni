# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real-time streaming helpers for Vidu S3 Avatar.

Implements the stateful components needed for chunked 0.5 s streaming Avatar
inference (matching upstream ``engine/runtime/backbone.py`` and
``engine/runtime/prompt_updates.py``):

* :class:`StreamingAudioBuffer` — ingests arbitrary-length PCM / float32 audio
  chunks, resamples to 48 kHz stereo via :func:`sinc_resample`, drains exact
  0.5 s (24 000-sample) chunks, and supports instant ``interrupt()`` flush.
* :class:`StreamingAvatarAudioEncoder` — incremental DAC + Wav2Vec2 audio
  conditioning with 5-token DAC overlap context and previous-chunk Wav2Vec2
  history, emitting ``(audio_ref[1, 64, 25], speech_cond[1, 768, 25])`` per chunk.
* :class:`AsyncPromptUpdater` — background single-thread T5Gemma prompt encoder
  with bounded LRU cache so live prompt edits do not stall active chunks.
* :class:`ViduS3AvatarStreamState` — per-session streaming state carried across
  0.5 s chunk boundaries.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import numpy as np
import torch

from .conditioning import (
    AUDIO_SAMPLE_RATE,
    CHUNK_SAMPLES,
    CHUNK_TOKENS,
    DAC_CONTEXT_TOKENS,
    HEAD_SECONDS,
    HEAD_TOKENS,
    sinc_resample,
)
from .utils import AvatarReferenceChange

HEAD_SAMPLES = round(AUDIO_SAMPLE_RATE * HEAD_SECONDS)
MUX_LEAD_SAMPLES = 2_000  # 1/24 s (1 frame at 24 fps) silent lead for portrait frame
_PROMPT_CACHE_SIZE = 32
_MAX_PREPARED_REFERENCES = 16

PromptEncoding = tuple[torch.Tensor, torch.Tensor]
PromptEncodeFn = Callable[[str], PromptEncoding]


def pcm16_bytes_to_stereo_48k(
    pcm: bytes,
    sample_rate: int = 24_000,
    *,
    channels: int = 1,
) -> torch.Tensor:
    """Decode signed little-endian PCM16 bytes to ``[1, 2, T]`` float32 at 48 kHz."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if channels not in (1, 2):
        raise ValueError(f"PCM channels must be 1 or 2, got {channels}")
    bytes_per_frame = 2 * channels
    if len(pcm) == 0:
        return torch.zeros((1, 2, 0), dtype=torch.float32)
    if len(pcm) % bytes_per_frame:
        raise ValueError(f"PCM byte length {len(pcm)} is not a multiple of {bytes_per_frame}")
    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if channels == 1:
        mono = torch.from_numpy(arr.copy())
        resampled = sinc_resample(mono, sample_rate, AUDIO_SAMPLE_RATE) if sample_rate != AUDIO_SAMPLE_RATE else mono
        return resampled.view(1, 1, -1).expand(1, 2, -1).contiguous()
    stereo = torch.from_numpy(arr.reshape(-1, 2).T.copy()).unsqueeze(0)
    if sample_rate != AUDIO_SAMPLE_RATE:
        stereo = sinc_resample(stereo, sample_rate, AUDIO_SAMPLE_RATE)
    return stereo.clamp(-1.0, 1.0).contiguous()


class StreamingAudioBuffer:
    """Thread-safe 48 kHz stereo audio ring buffer draining exact 0.5 s chunks."""

    def __init__(self, initial_waveform: torch.Tensor | None = None) -> None:
        self._lock = Lock()
        self._chunks: deque[torch.Tensor] = deque()
        self._buffered_samples = 0
        self._finished = False
        if initial_waveform is not None:
            self.append_waveform(initial_waveform)

    @property
    def buffered_samples(self) -> int:
        with self._lock:
            return self._buffered_samples

    @property
    def finished(self) -> bool:
        with self._lock:
            return self._finished

    def append_waveform(self, wave_48k: torch.Tensor) -> None:
        """Append ``[1, 2, T]`` float32 48 kHz samples."""
        if wave_48k.ndim != 3 or wave_48k.shape[:2] != (1, 2):
            raise ValueError(f"Expected [1, 2, T] 48 kHz waveform, got {tuple(wave_48k.shape)}")
        if wave_48k.shape[-1] == 0:
            return
        tensor = wave_48k.detach().cpu().float().clamp(-1.0, 1.0).contiguous()
        with self._lock:
            self._chunks.append(tensor)
            self._buffered_samples += int(tensor.shape[-1])

    def append_pcm16(self, pcm: bytes, sample_rate: int = 24_000, *, channels: int = 1) -> None:
        """Decode and append PCM16 bytes at *sample_rate*."""
        self.append_waveform(pcm16_bytes_to_stereo_48k(pcm, sample_rate, channels=channels))

    def interrupt(self) -> int:
        """Drop all queued unread audio immediately (matching ``session.interrupt``)."""
        with self._lock:
            dropped = self._buffered_samples
            self._chunks.clear()
            self._buffered_samples = 0
            return dropped

    def mark_finished(self) -> None:
        """Signal that no more audio will arrive; remaining tail will zero-pad."""
        with self._lock:
            self._finished = True

    def pop_chunk(self, *, pad_silence_if_empty: bool = True) -> torch.Tensor | None:
        """Pop one ``[1, 2, 24000]`` 0.5 s chunk.

        When fewer than 24 000 samples are queued:
          - If ``finished`` is True and samples remain, zero-pads the tail and returns it.
          - If empty and ``pad_silence_if_empty`` is True (live idle animation),
            returns a 0.5 s silent chunk so the avatar keeps breathing naturally.
          - Otherwise returns ``None``.
        """
        with self._lock:
            if self._buffered_samples == 0:
                if pad_silence_if_empty and not self._finished:
                    return torch.zeros((1, 2, CHUNK_SAMPLES), dtype=torch.float32)
                return None

            if self._buffered_samples < CHUNK_SAMPLES and not self._finished:
                if pad_silence_if_empty:
                    # Wait for a complete 0.5 s chunk only when partial data is still arriving;
                    # drain partial tail immediately if the caller asks for live silence fill.
                    pass
                else:
                    return None

            pieces: list[torch.Tensor] = []
            needed = CHUNK_SAMPLES
            while needed > 0 and self._chunks:
                head = self._chunks.popleft()
                take = min(needed, int(head.shape[-1]))
                pieces.append(head[..., :take])
                if take < head.shape[-1]:
                    self._chunks.appendleft(head[..., take:].contiguous())
                self._buffered_samples -= take
                needed -= take

            chunk = torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]
            if chunk.shape[-1] < CHUNK_SAMPLES:
                pad = torch.zeros((1, 2, CHUNK_SAMPLES - chunk.shape[-1]), dtype=torch.float32)
                chunk = torch.cat((chunk, pad), dim=-1)
            return chunk.contiguous()


class StreamingAvatarAudioEncoder:
    """Incremental 0.5 s Avatar audio encoder matching upstream ``_audio_condition``."""

    def __init__(
        self,
        audio_vae: Any,
        speech_encoder: Any,
        *,
        device: torch.device,
    ) -> None:
        if getattr(audio_vae, "downsampling_ratio", None) != 960:
            raise ValueError("Streaming Avatar audio requires the 48 kHz / 960 DAC grid")
        self.audio_vae = audio_vae
        self.speech_encoder = speech_encoder
        self.device = device
        self.previous_wave: torch.Tensor | None = None

    def reset(self) -> None:
        self.previous_wave = None

    def encode_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the ``1/6 s`` silent head window into ``(audio_ref[1,64,8], speech_cond[1,768,8])``."""
        silence = torch.zeros((1, 2, HEAD_SAMPLES), dtype=torch.float32)
        audio_ref = self.audio_vae.encode(silence)[..., -HEAD_TOKENS:]
        speech_cond = self.speech_encoder(silence).transpose(1, 2)[..., -HEAD_TOKENS:]
        if audio_ref.shape[-1] != HEAD_TOKENS or speech_cond.shape[-1] != HEAD_TOKENS:
            raise RuntimeError(
                f"Avatar head audio encoders must produce {HEAD_TOKENS} tokens, "
                f"got dac={audio_ref.shape[-1]} speech={speech_cond.shape[-1]}"
            )
        self.previous_wave = silence
        return audio_ref.to(self.device).contiguous(), speech_cond.to(self.device).contiguous()

    def encode_body_chunk(self, wave_48k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one 0.5 s ``[1, 2, 24000]`` chunk with overlap context into 25 tokens."""
        if self.previous_wave is None:
            raise RuntimeError("Call encode_head() before encode_body_chunk()")
        if wave_48k.shape != (1, 2, CHUNK_SAMPLES):
            raise ValueError(f"Expected [1, 2, {CHUNK_SAMPLES}] chunk, got {tuple(wave_48k.shape)}")
        stride = int(self.audio_vae.downsampling_ratio)
        context_samples = DAC_CONTEXT_TOKENS * stride
        dac_wave = torch.cat((self.previous_wave[..., -context_samples:], wave_48k), dim=-1)
        speech_wave = torch.cat((self.previous_wave, wave_48k), dim=-1)
        audio_ref = self.audio_vae.encode(dac_wave)[..., -CHUNK_TOKENS:]
        speech_cond = self.speech_encoder(speech_wave).transpose(1, 2)[..., -CHUNK_TOKENS:]
        if audio_ref.shape[-1] != CHUNK_TOKENS or speech_cond.shape[-1] != CHUNK_TOKENS:
            raise RuntimeError(
                f"Avatar body audio encoders must produce {CHUNK_TOKENS} tokens, "
                f"got dac={audio_ref.shape[-1]} speech={speech_cond.shape[-1]}"
            )
        self.previous_wave = wave_48k
        return audio_ref.to(self.device).contiguous(), speech_cond.to(self.device).contiguous()


class AsyncPromptUpdater:
    """Non-blocking prompt encoder with bounded LRU cache for live Avatar sessions."""

    def __init__(
        self,
        encode_fn: PromptEncodeFn,
        initial_prompt: str,
        initial_encoding: PromptEncoding,
        *,
        cache_size: int = _PROMPT_CACHE_SIZE,
    ) -> None:
        self._encode_fn = encode_fn
        self._cache_size = max(1, cache_size)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vidu-s3-prompt")
        self._cache: OrderedDict[str, PromptEncoding] = OrderedDict({initial_prompt: initial_encoding})
        self._active_prompt = initial_prompt
        self._pending: tuple[str, str] | None = None  # (event_id, prompt)
        self._inflight: tuple[str, Future[PromptEncoding]] | None = None
        self._lock = Lock()

    def submit(self, event_id: str, prompt: str) -> None:
        """Queue *prompt* for asynchronous encoding (last-write-wins)."""
        with self._lock:
            self._pending = (event_id, prompt)
            self._maybe_start_locked()

    def _maybe_start_locked(self) -> None:
        if self._pending is None or self._inflight is not None:
            return
        _, prompt = self._pending
        if prompt == self._active_prompt or prompt in self._cache:
            return
        self._inflight = (prompt, self._executor.submit(self._encode_fn, prompt))

    def poll(self) -> tuple[str | None, PromptEncoding | None, str | None]:
        """Collect completed encoding if ready.

        Returns ``(applied_event_id, encoding_or_None, failed_event_id)``.
        When the new prompt equals the currently active prompt, returns
        ``(event_id, None, None)`` to acknowledge the no-op switch.
        """
        with self._lock:
            failed_event_id: str | None = None
            if self._inflight is not None and self._inflight[1].done():
                caption, future = self._inflight
                self._inflight = None
                try:
                    encoded = future.result()
                except Exception:
                    if self._pending is not None and self._pending[1] == caption:
                        failed_event_id = self._pending[0]
                        self._pending = None
                else:
                    self._cache[caption] = encoded
                    self._cache.move_to_end(caption)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)

            applied_event_id: str | None = None
            encoding: PromptEncoding | None = None
            if self._pending is not None:
                event_id, prompt = self._pending
                if prompt == self._active_prompt or prompt in self._cache:
                    if prompt != self._active_prompt:
                        encoding = self._cache[prompt]
                        self._active_prompt = prompt
                    if prompt in self._cache:
                        self._cache.move_to_end(prompt)
                    applied_event_id = event_id
                    self._pending = None

            self._maybe_start_locked()
            return applied_event_id, encoding, failed_event_id

    def close(self) -> None:
        with self._lock:
            if self._inflight is not None:
                self._inflight[1].cancel()
                self._inflight = None
            self._pending = None
        self._executor.shutdown(wait=False)


@dataclass
class ViduS3AvatarStreamState:
    """Mutable per-request state for chunked real-time Avatar streaming."""

    resolution: tuple[int, int]  # (height, width)
    side: float
    seed: int
    total_body_chunks: int | None  # None => open-ended realtime stream until stop
    cond_latent: torch.Tensor
    hr_reference: torch.Tensor
    audio_encoder: StreamingAvatarAudioEncoder
    audio_buffer: StreamingAudioBuffer
    active_prompt_embed: torch.Tensor
    active_prompt_mask: torch.Tensor
    prompt_updater: AsyncPromptUpdater | None = None
    prompt_dirty: bool = False
    head_latent: torch.Tensor | None = None
    chunk_index: int = 0  # body chunk counter (0 = first body chunk merged with head)
    latent_start: int = 0
    prepared_references: OrderedDict[str, torch.Tensor] = field(default_factory=OrderedDict)
    active_references: tuple[torch.Tensor, ...] = ()
    reference_timeline: tuple[AvatarReferenceChange, ...] = ()
    reference_latents_by_index: dict[int, torch.Tensor] = field(default_factory=dict)
    prompt_timeline_embeds: list[torch.Tensor] = field(default_factory=list)
    prompt_timeline_masks: list[torch.Tensor] = field(default_factory=list)
    prompt_timeline_intervals: list[tuple[float, float]] = field(default_factory=list)
    prompt_timeline_idx: int = 0
    # Outputs from the most recently denoised body chunk (consumed by post_decode).
    pending_window_latent: torch.Tensor | None = None
    pending_audio_ref: torch.Tensor | None = None
    pending_mux_audio: torch.Tensor | None = None
    pending_is_first: bool = False
    max_prepared_references: int = _MAX_PREPARED_REFERENCES

    def remember_prepared_reference(self, ref_id: str, latent: torch.Tensor) -> None:
        self.prepared_references[ref_id] = latent
        self.prepared_references.move_to_end(ref_id)
        while len(self.prepared_references) > self.max_prepared_references:
            self.prepared_references.popitem(last=False)

    def close(self) -> None:
        if self.prompt_updater is not None:
            self.prompt_updater.close()
            self.prompt_updater = None
