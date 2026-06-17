# OFM_ACAF_VCE-main

Project scaffold for:

- `OFM`: optical-flow guidance / flow spatial mask
- `ACAF`: audio-centric adaptive fusion via `OGM + PRM`
- `VCE`: visual concept embedding for the fusion encoder

This project is organized for a staged training workflow:

1. generate an audio-aware manifest
2. pretrain the visual branch with `OFM + visual VCE`
3. pretrain the audio branch with `audio-VCE + clean-audio teacher distillation`
4. finetune the fusion model with `OFM + ACAF + VCE`

## Weight Policy

- Single-branch visual pretraining starts from the original ViT weights:
  - `/public/home/cit_bohandeng/deeplearning/vit_code/ViT-B_16.npz`
- Single-branch audio pretraining starts from the original ImageBind weights:
  - `/public/home/cit_bohandeng/deeplearning/ImageBind-main/.checkpoints/imagebind_huge.pth`
- Audio teacher distillation still uses the clean single-audio checkpoint as the
  teacher target source:
  - `/public/home/cit_bohandeng/deeplearning/ImageBind-main/output_imagebind_audio_single/ImageBind_Audio_Single_checkpoint.pth`
- Main finetuning initializes from the stage-1 / stage-2 checkpoints exported
  into `weights/V` and `weights/A`

## Layout

- `src/`: copied training entrypoints and manifest tools
- `manifests/`: local manifest copies generated for this project
- `scripts/`: runnable stage scripts
- `weights/`: exported pretraining checkpoints
- `weights/V/`: visual pretraining checkpoints
- `weights/A/`: audio pretraining checkpoints
- `output/`: checkpoints and logs for this project

The scripts call the original repos in `/public/home/cit_bohandeng/deeplearning`
directly. This project does not depend on `third_party/` symlinks.

## Default Manifest

The project currently ships with:

- `manifests/av_train_val_manifest_legacy.csv`
- `manifests/av_train_val_manifest_audio_3_2.csv`

The `audio_3_2` split is the default for all stage scripts.

## Recommended Order

```bash
bash scripts/00_generate_manifest_audio_3_2.sh
bash scripts/01_pretrain_visual_ofm_vce.sh
bash scripts/02_pretrain_audio_teacher_distill.sh
bash scripts/10_finetune_main_ofm_acaf_vce.sh
```

Use environment variables to override memory-sensitive defaults such as batch size and frame count.

## Stage-1 Controls

Two explicit stage-1 comparison scripts are available so checkpoints and logs do
not mix with older runs:

- `bash scripts/01a_pretrain_visual_vce_noflow.sh`
  - visual VCE pretraining without optical-flow guidance
- `bash scripts/01b_pretrain_visual_ofm_vce_frame.sh`
  - visual VCE pretraining with OFM enabled in true `frame` mask mode

## Stage-3 Finetune Variants

Three stage-3 scripts are provided for downstream comparison:

- `bash scripts/11_finetune_scoremean_baseline.sh`
  - score-level average baseline
- `bash scripts/12_finetune_concatfc_baseline.sh`
  - concat + FC baseline
- `bash scripts/13_finetune_ours_main.sh`
  - main OFM + ACAF + VCE experiment

They default to the `frame` stage-1 visual checkpoint. To switch to the
`noflow` visual checkpoint, run with:

```bash
VISUAL_STAGE1_VARIANT=noflow bash scripts/11_finetune_scoremean_baseline.sh
VISUAL_STAGE1_VARIANT=noflow bash scripts/12_finetune_concatfc_baseline.sh
VISUAL_STAGE1_VARIANT=noflow bash scripts/13_finetune_ours_main.sh
```

## Table-2 Single-Modality Wrappers

The remaining single-modality wrappers are:

- `bash scripts/20_fgclip_video_only.sh`
  - FG-CLIP video-only baseline
- `bash scripts/21_imagebind_audio_only.sh`
  - ImageBind audio-only baseline on the local `audio_3_2` manifest
- `bash scripts/22_ours_video_only.sh`
  - Ours video-only wrapper; defaults to `frame` stage-1 OFM, supports
    `OURS_VIDEO_VARIANT=frame|noflow|video`
- `bash scripts/23_ours_audio_only.sh`
  - Ours audio-only wrapper using the stage-2 audio teacher distillation script

Rows that are marked as `-` in the comparison table are not wrapped here.

## Table-2 Audio+Video Baselines

Wrappers for pure A+V baselines on the local `audio_3_2` manifest:

- `bash scripts/14_imagebind_av_baseline.sh`
  - ImageBind + ViT-B/16 baseline, no added OFM/ACAF/VCE modules
- `bash scripts/15_fgclip_imagebind_av_baseline.sh`
  - FG-CLIP + ImageBind baseline, no added OFM/ACAF/VCE modules

The staged wrappers below are also A+V experiments and already print three
metrics from the best fused step:

- `bash scripts/11_finetune_scoremean_baseline.sh`
- `bash scripts/12_finetune_concatfc_baseline.sh`
- `bash scripts/13_finetune_ours_main.sh`

## Table-4 Ablations

Dedicated wrappers for the `A+V` ablations in Table 4:

- `bash scripts/30_table4_baseline.sh`
  - baseline: no OFM, no ACAF
- `bash scripts/31_table4_w_ofm.sh`
  - with OFM only
- `bash scripts/32_table4_w_acaf.sh`
  - with ACAF only

Each wrapper prints the three metrics at the best fused step:

- fusion (`v+a`)
- video (`v`)
- audio (`a`)
