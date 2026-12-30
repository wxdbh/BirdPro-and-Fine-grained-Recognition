# Running the BirdPro code

[Repository overview](../README.md) · [Weight inventory](../MODEL_WEIGHTS.md)

Start in the repository root. The [manifest check](../README.md#inspect-the-split-without-a-gpu),
ZIP check and path-copy utility use only the Python 3 standard library. The training
commands below document the scripts and their prerequisites. They have not
been validated end to end against the paper.

## Check BirdPro.zip

The dataset has no verified public download. If you already have the archive,
check its directory against the default CSV before extracting anything.

```bash
python3 scripts/check_birdpro_archive.py /path/to/01_Dataset/BirdPro.zip
```

The [checker](../scripts/check_birdpro_archive.py) requires a single nonempty
entry for each referenced media path and each video's `stream/` flow array and
JSON. It uses the physical class folder even when an audio label was changed.
It ignores extra files and exits with an error on missing, empty or duplicate
entries. It does not read the media, validate checksums or run a model.

The archive checked here is 64,693,487,449 bytes. These are counts of matching
paths, before any grouping, pairing or decoding. Select another media CSV
with `--manifest`. See [the list of manifests](#relocate-a-manifest).

| CSV | Videos | Audio files | Flow arrays | JSON files |
| --- | ---: | ---: | ---: | ---: |
| Default and seed-42 mismatch (each) | 11,965 | 1,919 | 11,965 | 11,965 |
| Legacy | 12,347 | 1,932 | 12,347 | 12,347 |

**Keep the tracked split.** The archive contains 382 more videos and 13 more
recordings than the default CSV. Scanning all folders can change the sample
set. Extract a trusted copy outside the checkout into a fresh directory
(about 85 GB of uncompressed files). Set `BIRDPRO_DATA_ROOT` to the directory
that directly contains `videos/`, `audio/` and `stream/`. The ZIP stores these
at its root. The staged wrappers read MP4s for `image` rows and do not need
the extra `images/` tree.

**Use the configured flow tree.** In this archive the default videos have
`[T, 2, 56, 56]` arrays in `stream/flow_npy/`. Their `stream/flow_meta/` JSON
files have no populated sampling indices. The [loader](../src/train_imagebind_fgclip_fusion_baseline.py)
uses sampled video indices clamped to the available flow range when the
array has more entries than the number of sampled frames. Otherwise it
uses the array directly. The separate `stream_4/flow_npy_sampled/`
tree contains pre-sampled guides. The [shared configuration](../project_common.sh)
does not select that tree when you set `BIRDPRO_DATA_ROOT`.

## Environment

Use Bash and a separate Python environment. The main training wrappers pass
`--require_cuda`. Choose compatible CUDA builds of PyTorch and torchaudio
for the machine, then install the remaining [listed dependencies](../requirements.txt).

```bash
python3 -m venv ../birdpro-venv
source ../birdpro-venv/bin/activate
# Install your matched torch and torchaudio builds in this environment first.
python -m pip install -r requirements.txt
export PYTHON_BIN="$(command -v python)"
```

The dependency list is unpinned. The installation commands are a template.
Install the dependencies of the external
sources separately. Video decoding uses OpenCV with FFmpeg, and the audio
pipeline needs torchaudio support for MP3 and WAV. Keep the environment
active because some log parsers call `python` directly.

## Configure local paths

Replace the example paths with absolute paths. The trainer changes working
directory to ImageBind. Keep private files and generated CSVs outside Git.

```bash
export BIRDPRO_CODE_ROOT=/path/to/source-trees
export BIRDPRO_DATA_ROOT=/path/to/media-and-flow
export BIRDPRO_MANIFEST_ROOT=/path/to/local-manifests
```

[project_common.sh](../project_common.sh) uses these optional roots for the
staged wrappers. Without overrides it retains the original machine paths
and the tracked `manifests/` directory. Always set `PYTHON_BIN` as above on a
new machine. The numbered baseline scripts have [additional dependencies](#other-scripts).

```text
$BIRDPRO_CODE_ROOT/
  ImageBind-main/imagebind/          # data.py and models/imagebind_model.py
  vit_code/models/modeling_ib.py    # CONFIGS and VisionTransformer
  FG-CLIP-main/fgclip/              # for FG-CLIP runs
$BIRDPRO_DATA_ROOT/
  videos/<class>/<clip>.mp4
  audio/<class>/<recording>.mp3     # or .wav
  stream/flow_npy/<class>/<clip>.npy
  stream/flow_meta/<class>/<clip>.json
```

- The script adds `vit_code` to `PYTHONPATH` when the code root is set. The Python entry points still prepend a historical ViT path. If it exists, check which `models.modeling_ib` is imported. The matching local implementation and source revisions are missing from this repository.
- The [loader](../src/train_imagebind_fgclip_fusion_baseline.py) expects flow arrays shaped `[T, 2, H, W]` and can use `sampled_flow_indices` or `sampled_frame_indices` from JSON for alignment. Both configured directories must exist for the flow-enabled examples below. A missing guide can cause a batch to be skipped. The [paper](https://arxiv.org/html/2608.25520v1#S4.SS2) describes StreamFlow, but this tree has no complete flow extraction pipeline.
- Supply the [backbones](../MODEL_WEIGHTS.md#backbone-weights) separately. The paired pretraining scripts below build both encoders and request flow. Training stage 2 also needs the [clean-audio teacher](../MODEL_WEIGHTS.md#audio-teacher). With compatible [Frame and audio student initializers](../MODEL_WEIGHTS.md#archived-checkpoints) you can skip 01b and 02 for script 13.

## Relocate a manifest

The CSV loader reads `path` literally. Changing the media root alone leaves
the tracked CSV pointing at the original machine. To use the same rows, run
the following once with a fresh output directory and the variables above.

```bash
python3 scripts/relocate_manifest.py manifests/av_train_val_manifest_audio_3_2.csv \
  --data-root "${BIRDPRO_DATA_ROOT:?}" --output-dir "${BIRDPRO_MANIFEST_ROOT:?}"
python3 scripts/91_manifest_stats.py \
  --manifest "$BIRDPRO_MANIFEST_ROOT/av_train_val_manifest_audio_3_2.csv"
```

The [copy utility](../scripts/relocate_manifest.py) preserves the filename,
row order, split, modality, label, group ID and physical folder under
`videos/` or `audio/`. It refuses to overwrite a file. This works without
the media and **does not verify that any file can be opened**.

| Tracked file | How the scripts use it |
| --- | --- |
| [audio_3_2](../manifests/av_train_val_manifest_audio_3_2.csv) | Default for 01, 01b, 02, 10 and 13. The 194 classes have at least three train and two validation audio groups each. |
| [Dropped classes](../manifests/av_train_val_manifest_audio_3_2_dropped.csv) | Six exclusions and their reasons. This is a report. |
| [Train mismatch, seed 42](../manifests/av_train_val_manifest_audio_3_2_mismatch_train_seed42.csv) · [class mapping](../manifests/av_train_val_manifest_audio_3_2_mismatch_train_seed42_mapping.csv) | Only training audio labels change. To reuse this split, relocate the mismatch CSV too. Keep the original audio folders, even when the assigned label differs. The mapping is a lookup table. |
| [Legacy](../manifests/av_train_val_manifest_legacy.csv) | Separate 200-class inventory. Selecting a different directory does not change which filename a wrapper reads. |

In the [manifest loader](../src/train_imagebind_fgclip_fusion_baseline.py),
`image` denotes the visual modality, including MP4 clips. The staged defaults
use `class_only` and `first_image_all_audio`. A group with several video
segments contributes its first sorted path. The statistics in the README
count rows, groups and potential pairs before decoding or filtering.

**Generating a split is a separate operation.** [00](../scripts/00_generate_manifest_audio_3_2.sh)
scans local class folders and writes a new split and dropped-class report.
[40](../scripts/40_generate_manifest_audio_3_2_mismatch.sh) writes a mismatch
CSV and mapping, defaulting to training audio and seed 42. Both can overwrite
files in the selected manifest directory. Without an override these are tracked
paths. Some mismatch wrappers call 40 automatically if the requested CSV is absent.

## Training entry points

These two paths use different stage-1 filenames. Choose one path in a fresh
checkout with all inputs available. The examples show existing wrapper defaults.

| Fusion wrapper | Visual input | Audio input | Selection on `val` |
| --- | --- | --- | --- |
| [10](../scripts/10_finetune_main_ofm_acaf_vce.sh) | [01](../scripts/01_pretrain_visual_ofm_vce.sh) | [02](../scripts/02_pretrain_audio_teacher_distill.sh) | `fused_pair_acc + 0.55 * audio_pair_acc` |
| [13](../scripts/13_finetune_ours_main.sh) | [01b](../scripts/01b_pretrain_visual_ofm_vce_frame.sh) by default | [02](../scripts/02_pretrain_audio_teacher_distill.sh) | `fused_pair_acc` |

```bash
# Path through script 10
bash scripts/01_pretrain_visual_ofm_vce.sh
bash scripts/02_pretrain_audio_teacher_distill.sh
bash scripts/10_finetune_main_ofm_acaf_vce.sh
```

```bash
# Path through script 13
bash scripts/01b_pretrain_visual_ofm_vce_frame.sh
bash scripts/02_pretrain_audio_teacher_distill.sh
bash scripts/13_finetune_ours_main.sh
```

Both 01 and 01b currently use frame masks. In 13, `frame` identifies the
initial checkpoint variant, while the [fusion helper](../scripts/_finetune_stage3_common.sh)
defaults to a video-level mask. Script 13 may launch missing pretraining
stages and clean up newly created checkpoints. Read the
[retention rules](../MODEL_WEIGHTS.md#fusion-outputs-and-retention) before running.

## Validation and model selection

The [VCE trainer](../src/train_imagebind_fgclip_fusion_vce.py) and
[distillation trainer](../src/train_imagebind_fgclip_fusion_distill.py) call
[`evaluate`](../src/train_imagebind_fgclip_fusion_baseline.py) during training.
The examples above validate every 100 steps. This checkout provides no
standalone evaluation command for a released paper checkpoint.

- `summarize_metrics` averages logits by pair ID before taking the predicted class. Read `v+a(pair)`, `v(pair)` and `a(pair)` from the same validation step. Segment accuracy and independent running maxima answer different questions.
- For 01 and 01b the selection score has zero audio weight. For 02 it is `fused_pair_acc + 2 * audio_pair_acc`. For 10 and 13 see the table above. A weighted score can exceed one.
- Wrapper logs go to `logs/`. Inspect the trainer's `*_log.log` and any `*_failed_files.tsv` in the stage directory under `weights/V/`, `weights/A/` or `output/`. Missing or rejected samples can change which pairs are evaluated.

## Other scripts

- [14](../scripts/14_imagebind_av_baseline.sh), [15 FG-CLIP](../scripts/15_fgclip_imagebind_av_baseline.sh) and [21](../scripts/21_imagebind_audio_only.sh) invoke external `run_train_*.sh` files under ImageBind. The FG-CLIP wrapper probes `transformers`, `pytorchvideo` and `ftfy` and may try a machine-specific fallback interpreter.
- [20](../scripts/20_fgclip_video_only.sh) hard-codes a separate data root and external `clip_code/train_clip.py`, uses FG-CLIP weights and specifies its own split. [22](../scripts/22_ours_video_only.sh) and [23](../scripts/23_ours_audio_only.sh) wrap the paired pretraining scripts. [Stable fusion](../scripts/16_finetune_ours_stable_fusion.sh) expects separate single-branch baseline checkpoints.
- The [scripts directory](../scripts/) also contains ablations (30–33), mismatch experiments (41–52), fusion comparisons and sensitivity sweeps. Historical table numbers in filenames do not establish a match to a paper row. Several wrappers [delete checkpoints on exit](../MODEL_WEIGHTS.md#fusion-outputs-and-retention).
- [93](../scripts/93_run_visualize_paper_figures.sh) produces visualizations and can trigger pretraining before checking the final checkpoint. [The Slurm template](../scripts/job_BASE.slurm) depends on local portal files and scheduler settings.
