# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online Vidu S3 Avatar client for both HTTP (/v1/videos/sync) and WebSocket (/v1/realtime/video).

Examples:
    # 1. Synchronous HTTP video generation via OpenAI-compatible /v1/videos/sync
    python examples/online_serving/vidu_s3/avatar_realtime_client.py http \
        --base-url http://localhost:8000 \
        --portrait portrait.png \
        --audio speech.wav \
        --prompt "The presenter smiles warmly and greets the audience." \
        --duration 4.0 \
        --output avatar_sync.mp4

    # 2. Interactive real-time WebSocket streaming via /v1/realtime/video
    python examples/online_serving/vidu_s3/avatar_realtime_client.py realtime \
        --ws-url ws://localhost:8000/v1/realtime/video \
        --portrait portrait.png \
        --audio speech.wav \
        --prompt "The presenter smiles calmly." \
        --live-prompt "The presenter laughs enthusiastically." \
        --live-reference mug.png \
        --output avatar_stream.m4s
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
from pathlib import Path

import httpx
import pybase64
import soundfile as sf
import websockets


def _file_to_data_uri(path: Path, default_mime: str) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    encoded = pybase64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime or default_mime};base64,{encoded}"


def run_http_sync(args: argparse.Namespace) -> None:
    portrait_path = Path(args.portrait)
    audio_path = Path(args.audio)
    payload: dict = {
        "prompt": args.prompt,
        "fps": 24,
        "seed": args.seed,
        "image_reference": {"image_url": _file_to_data_uri(portrait_path, "image/png")},
        "audio_reference": {"audio_url": _file_to_data_uri(audio_path, "audio/wav")},
        "extra_params": {
            "backbone_resolution": args.resolution,
            **({"duration": args.duration} if args.duration is not None else {}),
        },
    }
    if args.reference_images:
        payload["image_reference"] = [
            {"image_url": _file_to_data_uri(portrait_path, "image/png")},
            *[{"image_url": _file_to_data_uri(Path(p), "image/png")} for p in args.reference_images],
        ]

    url = f"{args.base_url.rstrip('/')}/v1/videos/sync"
    with httpx.Client(timeout=600.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        out_path = Path(args.output)
        out_path.write_bytes(resp.content)
        print(f"Saved {len(resp.content):,} bytes to {out_path}")


async def run_realtime_ws(args: argparse.Namespace) -> None:
    portrait_uri = _file_to_data_uri(Path(args.portrait), "image/png")
    wave, sr = sf.read(args.audio, dtype="int16", always_2d=True)
    mono_pcm = wave[:, 0].astype("<i2").tobytes()
    bytes_per_half_sec = sr  # 0.5 s * sr samples * 2 bytes/sample

    out_path = Path(args.output)
    received_bytes = bytearray()

    async with websockets.connect(args.ws_url, max_size=16 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "session.start",
                    "prompt": args.prompt,
                    "format": "m4s",
                    "fps": 24,
                    "seed": args.seed,
                    "image_reference": {"image_url": portrait_uri},
                    "extra_params": {"backbone_resolution": args.resolution},
                }
            )
        )

        # Stream PCM16 audio in 0.5 s chunks plus optional mid-stream prompt/reference updates.
        async def feed_interactions() -> None:
            chunk_idx = 0
            for offset in range(0, len(mono_pcm), bytes_per_half_sec):
                pcm_slice = mono_pcm[offset : offset + bytes_per_half_sec]
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.interaction",
                            "interaction": {
                                "event_id": f"audio-{chunk_idx}",
                                "event": {
                                    "multi_modal_data": {
                                        "audio": {
                                            "action": "append",
                                            "pcm_b64": pybase64.b64encode(pcm_slice).decode("ascii"),
                                            "sample_rate": int(sr),
                                            "channels": 1,
                                        }
                                    }
                                },
                            },
                        }
                    )
                )
                if chunk_idx == 1 and args.live_prompt:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.interaction",
                                "interaction": {
                                    "event_id": "prompt-live-1",
                                    "event": {"prompt": args.live_prompt},
                                },
                            }
                        )
                    )
                if chunk_idx == 1 and args.live_reference:
                    ref_uri = _file_to_data_uri(Path(args.live_reference), "image/png")
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.interaction",
                                "interaction": {
                                    "event_id": "ref-live-1",
                                    "event": {
                                        "multi_modal_data": {
                                            "reference": {
                                                "action": "batch",
                                                "images": {"prop_1": ref_uri},
                                                "active_reference_ids": ["prop_1"],
                                            }
                                        }
                                    },
                                },
                            }
                        )
                    )
                chunk_idx += 1
                await asyncio.sleep(0.1)

            await ws.send(
                json.dumps(
                    {
                        "type": "session.interaction",
                        "interaction": {
                            "event_id": "audio-finish",
                            "event": {"multi_modal_data": {"audio": {"action": "finish"}}},
                        },
                    }
                )
            )

        feeder = asyncio.create_task(feed_interactions())
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    received_bytes.extend(message)
                else:
                    event = json.loads(message)
                    msg_type = event.get("type")
                    if msg_type == "error":
                        raise RuntimeError(f"Server error: {event}")
                    if msg_type == "session.done":
                        print(f"Session done: {event}")
                        break
        finally:
            await feeder

    out_path.write_bytes(bytes(received_bytes))
    print(f"Saved {len(received_bytes):,} bytes of fragmented MP4 stream to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vidu S3 Avatar online serving client")
    sub = parser.add_subparsers(dest="mode", required=True)

    http_p = sub.add_parser("http", help="Synchronous HTTP POST /v1/videos/sync")
    http_p.add_argument("--base-url", default="http://localhost:8000")
    http_p.add_argument("--portrait", required=True)
    http_p.add_argument("--audio", required=True)
    http_p.add_argument("--prompt", required=True)
    http_p.add_argument("--reference-images", nargs="*", default=None)
    http_p.add_argument("--duration", type=float, default=None)
    http_p.add_argument("--resolution", default="512")
    http_p.add_argument("--seed", type=int, default=42)
    http_p.add_argument("--output", default="avatar_sync.mp4")

    ws_p = sub.add_parser("realtime", help="Interactive WebSocket /v1/realtime/video")
    ws_p.add_argument("--ws-url", default="ws://localhost:8000/v1/realtime/video")
    ws_p.add_argument("--portrait", required=True)
    ws_p.add_argument("--audio", required=True)
    ws_p.add_argument("--prompt", required=True)
    ws_p.add_argument("--live-prompt", default=None, help="Optional mid-stream prompt update sent after chunk 1")
    ws_p.add_argument("--live-reference", default=None, help="Optional mid-stream reference image sent after chunk 1")
    ws_p.add_argument("--resolution", default="512")
    ws_p.add_argument("--seed", type=int, default=42)
    ws_p.add_argument("--output", default="avatar_stream.m4s")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "http":
        run_http_sync(args)
    else:
        asyncio.run(run_realtime_ws(args))


if __name__ == "__main__":
    main()
