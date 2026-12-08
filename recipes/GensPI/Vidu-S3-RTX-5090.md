# Vidu S3 — NVIDIA RTX 5090

> Audio-driven avatar video and reference-guided video editing at 24 fps

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Runtime: Native vLLM-Omni pipeline; no Vidu runtime import
- Modes: Offline inference (`Omni`), OpenAI-compatible online serving (`/v1/videos`, `/v1/videos/sync`), and real-time interactive Avatar streaming (`/v1/realtime/video`); one request at a time
- Online serving: Supported via standard `multi_modal_data` (`image`, `audio`, `timeline_guides`, `video`), OpenAI `/v1/videos*`, and WebSocket `/v1/realtime/video` (Avatar)
- Hardware: NVIDIA GeForce RTX 5090 32 GiB (1–4 GPUs) or 8-GPU 4+4 disaggregated Avatar topology
- Recommended deployment: Mini on one GPU with the text encoder on a second GPU or the host; Pro on four GPUs with `tensor_parallel_size=4`; real-time 8-GPU Avatar via `vllm_omni/deploy/vidu_s3_avatar_disagg.yaml`
- Maintainer: Community

Vidu S3 is a two-task diffusion video model. Each task ships a dense INT8
**Mini** backbone and a W4A8 MoE **Pro** backbone, and both backbones share one
INT8 refiner per task.

## Supported model contract

### Tasks and inputs

| Task | Text prompt | Media condition | Shared entrypoint |
| --- | --- | --- | --- |
| Avatar | Required; plain text or a JSON timeline | One portrait image, driving audio (WAV/MP3/FLAC/MP4/PCM resampled to 48 kHz), plus 0–3 optional dynamic reference images | `Omni.generate`, `/v1/videos*`, `/v1/realtime/video` |
| Editing | Required; one static segment | One source video plus one or two ordered reference images | `Omni.generate`, `/v1/videos*` |

`model_config["model_variant"]` selects the backbone and task. It must be one
of `avatar-mini`, `avatar-pro`, `editing-mini` or `editing-pro`. Pass the
matching optional `task_type` to `Omni` for startup validation. `Omni.generate`
takes the prompt and sampling parameters. The text encoder is the only optional
component: without a local copy the pipeline resolves it from
`google/t5gemma-9b-9b-prefixlm-it`.

### Output

| Category | Specification |
| --- | --- |
| Container | H.264 MP4 at 24 fps with the required `AI-generated` watermark |
| Duration | Avatar `num_frames = 1 + 12*N`, 25..1441 (1–60 s); Editing follows the source |
| Geometry | `backbone_resolution` sets the backbone area, `512` (the default) is 512² pixels, at the source or portrait aspect ratio, rounded to 16; the refiner doubles both axes. Editing references and the source are resized bilinearly to that area |
| Audio | Avatar muxes the driving audio as a 48 kHz AAC track; Editing exports video only |
| Audio alignment | Avatar prepends one video frame of silence (1/24 s) so the first frame matches the portrait |
| Frames returned | Exactly the requested count; VAE grid padding is cropped |

Plain Avatar text is one segment. For timestamped Avatar prompts, pass a JSON
string such as `[{"start": 0, "end": 1, "prompt": "smile"}, {"start": 1,
"end": 2, "prompt": "wave"}]`. Editing accepts one static segment.

Editing reads the source at 24 fps. By default it edits the whole clip;
`num_frames` above 1 edits only that many leading frames, and a source shorter
than the request fails. Requests are rejected for `num_outputs_per_prompt > 1`,
for an `fps`/`frame_rate` other than 24, and for `watermarking=False`.

### Profiles provided by this recipe

| Profile | Devices | Purpose |
| --- | ---: | --- |
| Mini, single GPU | 1 | Editing or Avatar; the text encoder goes on another GPU or the host |
| Mini, CP2 / CP4 | 2 or 4 | Sequence-parallel backbone and refiner; text encoder on the host |
| Pro, TP4 | 4 | MoE backbone, refiner, VAE and text encoder sharded over four ranks |

## References

- Model card and weights: <https://huggingface.co/GensPI/Vidu-S3>
- Technical report: <https://arxiv.org/abs/2612.05429>
- Supported models: [`docs/models/supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`docs/user_guide/diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Prepare the checkpoint

Pass the Hub repository to `Omni`. The generic entrypoint resolves the Hub
snapshot automatically, then the pipeline selects the requested variant. The
repository is large, so use the local-directory form below for air-gapped hosts
or predictable startup. Authenticate first with `hf auth login` if the model
access is gated.

```python
omni = Omni(model="GensPI/Vidu-S3", model_config={"model_variant": "editing-mini"}, ...)
```

On a host without Hub access, or to pin a revision, assemble the same layout
once with `hf download` and pass the local directory instead:

```bash
export VIDU_S3_ROOT=/path/to/Vidu-S3

# Editing Mini
hf download GensPI/Vidu-S3 --local-dir "$VIDU_S3_ROOT" \
  --include 'model_index.json' 'lightvae/*' 'editing-mini/*' 'refiner/editing/*'
# Avatar Mini
hf download GensPI/Vidu-S3 --local-dir "$VIDU_S3_ROOT" \
  --include 'avatar-mini/*' 'refiner/avatar/*' 'audio_vae/*'
hf download facebook/wav2vec2-base-960h \
  --local-dir "$VIDU_S3_ROOT/local/wav2vec"
```

```text
$VIDU_S3_ROOT/
├── model_index.json                 # maps model_variant to its backbone partition
├── editing-mini/backbone/quantized/ # INT8 shards, config and export manifest
├── refiner/editing/quantized/
└── lightvae/decoder.safetensors
```

The Wan2.2 teacher VAE, T5Gemma and wav2vec2 stay in their upstream
repositories and are resolved from there. Download them into the snapshot to
keep a run fully offline:

```bash
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$VIDU_S3_ROOT/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "$VIDU_S3_ROOT/local/text_encoder"
hf download facebook/wav2vec2-base-960h --local-dir "$VIDU_S3_ROOT/local/wav2vec"  # Avatar
```

`ffmpeg` is required on `PATH` for Editing sources and MP4 output.

## License

The integration code is Apache-2.0 under the project's [license](../../LICENSE),
and each source file carries its SPDX header. The weights are separate
artifacts under the Vidu S3 Community Model License, reproduced in
[`LICENSE.model.txt`](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt).
Read it before downloading: it grants rights worldwide except in the Excluded
Territories (the European Union, the United Kingdom, the United States and the
Republic of Korea), requires separate written authorization once annual revenue
from products built on the model exceeds USD 1,000,000, and carries the
acceptable-use terms in Exhibit A.

[`NOTICE`](../../vllm_omni/diffusion/models/vidu_s3/NOTICE) and
[`THIRD_PARTY_NOTICES.md`](../../vllm_omni/diffusion/models/vidu_s3/THIRD_PARTY_NOTICES.md)
carry the component terms: the Wan-derived LightVAE decoder code and the Wan2.2
encoder are Apache-2.0, the audio VAE is MIT over Descript Audio Codec, and
T5Gemma adds the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and
the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
The snapshot ships the agreement and the release's own notices.

## Hardware

| Item | Value |
| --- | --- |
| Accelerator | NVIDIA GeForce RTX 5090 |
| Per-device memory | 32,607 MiB (about 31.8 GiB) |
| Device count | 1 to 4, one per rank |
| Host memory | About 12.7 MB per 1376x768 decoded frame stays resident until the MP4 is written, and roughly four copies of that list are live while it is encoded |

The video stack does not fit resident: a Mini backbone is 26.3 GB, an Avatar
refiner 16.7 GB, an Editing refiner 8.5 GB, and the Wan2.2 encoder plus LightVAE
decoder of the codec about 3 GB. The pipeline therefore loads the VAE, releases
it, loads the backbone, releases it, then loads the refiner beside the VAE, so a
request peaks at its largest stage.
The Mini text encoder is a separate 17 GiB encoder half and is not released
between requests: it does not fit beside the Mini backbone on one 32 GiB card,
which is why the single-GPU profile places it on a second GPU or the host.

## Software environment

| Item | Value |
| --- | --- |
| vLLM | 0.34.0 |
| vLLM-Omni | This checkout |
| PyTorch | 2.14.0+cu130 |
| Precision | Mini INT8 backbone, Pro W4A8 backbone, BF16 activations and VAE |
| Extra packages | `av`, `soundfile` |

## Offline generation

### Mini Editing on one GPU

`text_encoder_device` is a `model_config` value. It may name any GPU that
holds no rank, or `"cpu"`:

```python
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "editing-mini", "text_encoder_device": "cuda:1"},
    task_type="editing",
    enforce_eager=True,
)
sp = OmniDiffusionSamplingParams()
sp.seed = 42
sp.extra_args = {
    "video_path": "source.mp4",
    "reference_image_paths": ["ref.png"],
    "backbone_resolution": "512",
}
out = omni.generate("turn the speaker's jacket into a hiking shell", sp, use_tqdm=False)
open("editing.mp4", "wb").write(out[0].images[0])
omni.close()
```

### Mini Avatar on one GPU

`num_frames` counts the portrait frame. When omitted, Avatar uses 25 frames.
`1 + 12*N` gives `N` half-second
chunks; the audio must cover `(num_frames - 1) / 24` seconds.

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "avatar-mini", "text_encoder_device": "cpu"},
    task_type="avatar",
    enforce_eager=True,
)
sp = OmniDiffusionSamplingParams()
sp.num_frames = 49
sp.seed = 42
sp.extra_args = {"image_path": "portrait.png", "audio_path": "speech.wav"}
out = omni.generate("the presenter smiles and waves", sp, use_tqdm=False)
open("avatar.mp4", "wb").write(out[0].images[0])
omni.close()
```

### Mini CP2 / CP4

Every GPU must become a Ulysses rank, so pass the text encoder to the host and
keep `num_frames` and the canvas unchanged:

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "editing-mini", "text_encoder_device": "cpu"},
    ulysses_degree=4,
    task_type="editing",
    enforce_eager=True,
)
```

The pipeline rejects, at construction, a launch that puts ranks in TP, CFG,
pipeline or data parallelism alongside the sequence group, and rejects
`ring_degree` or `allgather_degree` above 1.

### Pro TP4

Four ranks with `tensor_parallel_size=4`; the Pro checkpoints ship four weight
slices. The text encoder shards over the same group, so
`text_encoder_device` is rejected:

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "avatar-pro"},
    tensor_parallel_size=4,
    task_type="avatar",
    enforce_eager=True,
)
```

## Request fields

Startup configuration uses `model_config`:

| Field | Meaning |
| --- | --- |
| `model_variant` | Required backbone and task selection (`avatar-pro`, `avatar-mini`, `editing-pro`, `editing-mini`) |
| `text_encoder_device` | Non-TP text encoder placement; omit under TP4 |
| `resident_mode` | `staged` (default offline), `resident` (default for streaming/online low-latency), or `auto` (>=64 GiB GPU) |
| `attention_backend` | `auto` (default), `sdpa`, `flash_attn`, or `sage` |
| `i0_renoise_t` | Optional Avatar head renoise sigma in `[0, 1)` (default `0.0`) |
| `sink_clean` | Optional Avatar clean-sink attention override (`bool`) |
| `timesteps` | Optional custom Euler timestep schedule |
| `backbone_gemm_backend`, `refiner_gemm_backend` | Optional GEMM backend override (`bf16`, `int8`, `w4a8`) |
| `max_num_frames` | Optional maximum Avatar frame limit (default `1441`, 60 s) |
| `task_type` | Optional startup check matching the variant task |

`OmniDiffusionSamplingParams` carries request sampling values:

| Field | Default | Meaning |
| --- | --- | --- |
| `num_frames` | 1 at the framework boundary | Avatar treats 1 as omitted and uses 25 (or `duration`); Editing treats 1 as whole source |
| `seed` | 42 | Sampling seed |

`sp.extra_args` (or standard `multi_modal_data` / OpenAI `/v1/videos` fields) carries media and model-specific values:

| Field | Meaning |
| --- | --- |
| `backbone_resolution` | `384`, `512`, `768`, `360p`, `480p`, `540p`, `720p` or `1080p`; default `512` |
| `duration` | Avatar clip duration in seconds (positive multiple of `0.5`); alternative to `num_frames` |
| `image_path`, `audio_path` | Avatar portrait and driving audio (also accepted via `multi_modal_data["image"]` / `["audio"]`) |
| `reference_timeline` | Avatar dynamic reference timeline (`[{"start": 0.0, "images": [...]}, ...]`, 0–3 images per step) |
| `reference_image_paths` | Static reference images (1–3 for Avatar, 1–2 for Editing; Avatar also accepts `timeline_guides`) |
| `video_path` | Editing source video (also accepted via `multi_modal_data["video"]`) |

## Online serving and real-time Avatar streaming

- **OpenAI `/v1/videos` & `/v1/videos/sync`**: Pass `image_reference` (portrait plus optional 1–3 reference images), `audio_reference` (WAV/MP3/FLAC/MP4/Ogg), optional `timeline_guides`, and `extra_params` (`backbone_resolution`, `duration`, `reference_timeline`). See [`examples/online_serving/vidu_s3/avatar_realtime_client.py`](../../examples/online_serving/vidu_s3/avatar_realtime_client.py).
- **WebSocket `/v1/realtime/video` (Avatar)**: Streams 0.5 s fragmented MP4 (`m4s`) chunks (13 frames on chunk 0 with 1/24 s audio lead, 12 frames per subsequent chunk) with live mid-stream `session.interaction` updates for `prompt` (async T5Gemma encoding), `reference` (`prepare` / `batch` / `discard` for 0–3 active images), and `audio` (`append` PCM16 / `interrupt` / `finish`).
- **Disaggregated 8-GPU (4+4) Avatar**: [`vllm_omni/deploy/vidu_s3_avatar_disagg.yaml`](../../vllm_omni/deploy/vidu_s3_avatar_disagg.yaml) splits `ViduS3AvatarBackbonePipeline` (GPUs 4–7) and `ViduS3AvatarRefinerPipeline` (GPUs 0–3) over `SharedMemoryConnector` with `async_chunk: true`.

## Verification

```bash
ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,duration,sample_rate \
  -of json editing.mp4
```

An Editing result carries one 24 fps video stream with exactly the requested
frame count. An Avatar result adds a 48 kHz AAC track whose duration matches
the video.

## Supported features

Use the shared guides for launch syntax and feature semantics; the table lists
the Vidu S3-specific status and topology.

| Feature | Vidu S3 status | Guide |
| --- | --- | --- |
| Sequence parallel | Mini only; Ulysses across the whole run (`ulysses_degree` 1, 2 or 4), no ring or allgather | [Sequence parallel](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| Tensor parallel | Pro only; exactly TP4 over four GPUs, sharding attention heads, MoE experts, VAE and text encoder | [Tensor parallel](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md) |
| Text-encoder placement | One copy on rank 0 without TP (CUDA or host); sharded over the TP ranks with TP | — |
| VAE parallelism | Not wired to `vae_patch_parallel_size`; Pro's codec shards encode and decode spatially over the TP ranks | [VAE parallelism](../../docs/user_guide/diffusion/parallelism/vae_parallelism.md) |
| CFG parallel, pipeline parallel, HSDP | Not supported; rejected at construction | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Step execution & real-time streaming | Supported for Avatar (one request at a time, eager execution, `/v1/realtime/video` + `prompt`/`reference`/`audio` interactions); Editing remains offline/batch-free | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Online serving | Supported via OpenAI `/v1/videos`, `/v1/videos/sync`, and WebSocket `/v1/realtime/video` | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Batching, CUDA graphs, cache acceleration, LoRA, offload | Not supported; one request at a time and eager execution only | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Quantization | Shipped pre-quantized (Mini INT8, Pro W4A8) with optional `bf16` export support; online quantization knobs do not apply | [Quantization](../../docs/user_guide/diffusion_features.md#quantization-methods) |
