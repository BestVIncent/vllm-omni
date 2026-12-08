# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline Vidu S3 Avatar generation with prompt and reference image timelines.

Examples:
    # Single-GPU Mini Avatar with static portrait + driving audio
    python examples/offline_inference/vidu_s3/avatar_infer.py \
        --model GensPI/Vidu-S3 \
        --variant avatar-mini \
        --text-encoder-device cpu \
        --portrait portrait.png \
        --audio speech.wav \
        --prompt "The presenter smiles warmly and speaks to the camera." \
        --duration 4.0 \
        --output avatar.mp4

    # Avatar with dynamic Reference Timeline (0-3 reference images switched by timestamp)
    python examples/offline_inference/vidu_s3/avatar_infer.py \
        --model /path/to/Vidu-S3 \
        --variant avatar-pro \
        --tensor-parallel-size 4 \
        --portrait portrait.png \
        --audio speech.wav \
        --prompt '[{"start": 0, "end": 2, "prompt": "smiles and holds up a mug"}, {"start": 2, "end": 4, "prompt": "sets the mug down"}]' \
        --reference-timeline '[{"start": 0.0, "images": ["mug.png"]}, {"start": 2.0, "images": []}]' \
        --duration 4.0 \
        --output avatar_refs.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Vidu S3 Avatar inference")
    parser.add_argument("--model", required=True, help="Hub repo (GensPI/Vidu-S3) or local snapshot path")
    parser.add_argument("--variant", default="avatar-mini", choices=["avatar-mini", "avatar-pro"])
    parser.add_argument("--portrait", required=True, help="Path to initial portrait image")
    parser.add_argument("--audio", required=True, help="Path to driving audio (WAV/MP3/FLAC/MP4/etc.)")
    parser.add_argument("--prompt", required=True, help="Plain text prompt or JSON prompt timeline")
    parser.add_argument(
        "--reference-timeline",
        default=None,
        help="Optional JSON string or path to reference timeline JSON ([{start, images}, ...])",
    )
    parser.add_argument(
        "--reference-images",
        nargs="*",
        default=None,
        help="Optional 1-3 static reference image paths active from t=0",
    )
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds (multiples of 0.5 s)")
    parser.add_argument("--num-frames", type=int, default=None, help="Frame count (1 + 12*N, overrides --duration)")
    parser.add_argument("--resolution", default="512", help="Backbone resolution preset (384, 512, 768, 480p, 720p...)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention-backend", default="auto", choices=["auto", "sdpa", "flash_attn", "sage"])
    parser.add_argument("--i0-renoise-t", type=float, default=0.0, help="Optional Avatar i0 renoise sigma in [0, 1)")
    parser.add_argument("--resident-mode", default="staged", choices=["staged", "resident", "auto"])
    parser.add_argument("--text-encoder-device", default=None, help="Device for non-TP T5Gemma (e.g. 'cpu', 'cuda:1')")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--ulysses-degree", type=int, default=1)
    parser.add_argument("--output", default="avatar.mp4", help="Output MP4 path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config: dict = {
        "model_variant": args.variant,
        "attention_backend": args.attention_backend,
        "i0_renoise_t": args.i0_renoise_t,
        "resident_mode": args.resident_mode,
    }
    if args.text_encoder_device is not None:
        model_config["text_encoder_device"] = args.text_encoder_device

    omni = Omni(
        model=args.model,
        model_config=model_config,
        task_type="avatar",
        tensor_parallel_size=args.tensor_parallel_size,
        ulysses_degree=args.ulysses_degree,
        enforce_eager=True,
    )
    try:
        sp = OmniDiffusionSamplingParams(seed=args.seed, fps=24)
        if args.num_frames is not None:
            sp.num_frames = args.num_frames
        extra_args: dict = {"backbone_resolution": args.resolution}
        if args.duration is not None and args.num_frames is None:
            extra_args["duration"] = args.duration
        if args.reference_timeline is not None:
            ref_path = Path(args.reference_timeline)
            extra_args["reference_timeline"] = (
                str(ref_path) if ref_path.is_file() else json.loads(args.reference_timeline)
            )
        elif args.reference_images:
            extra_args["reference_image_paths"] = list(args.reference_images)
        sp.extra_args = extra_args

        prompt_payload = {
            "prompt": args.prompt,
            "multi_modal_data": {
                "image": str(Path(args.portrait).resolve()),
                "audio": str(Path(args.audio).resolve()),
            },
        }
        outputs = omni.generate(prompt_payload, sp, use_tqdm=False)
        mp4_bytes = outputs[0].images[0]
        out_path = Path(args.output)
        out_path.write_bytes(mp4_bytes)
        print(f"Saved {len(mp4_bytes):,} bytes to {out_path}")
    finally:
        omni.close()


if __name__ == "__main__":
    main()
