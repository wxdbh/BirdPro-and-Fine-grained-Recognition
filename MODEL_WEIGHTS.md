# Model weights

[BirdPro / ACF-Net](README.md) · [Environment and data layout](docs/reproduction.md#configure-local-paths)

This repository contains **no model checkpoints**. The [GitHub Releases page](https://github.com/wxdbh/BirdPro-and-Fine-grained-Recognition/releases)
has no BirdPro weight bundle. The paths below describe inputs and outputs of
the scripts. Only the backbone links point to public files hosted by their
original providers.

## Backbone weights

The [shared configuration](project_common.sh) derives these locations from
`BIRDPRO_CODE_ROOT`. Both backbones are constructed even in the staged
single-branch runs (`01b` and `02`).

| Input under `$BIRDPRO_CODE_ROOT/` | Upstream source | What remains unverified |
| --- | --- | --- |
| `vit_code/ViT-B_16.npz` | [Google ViT model catalogue](https://github.com/google-research/vision_transformer) · [ImageNet-21k NPZ](https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz) | Multiple ViT variants share this filename. The example identifies a public source only. The original variant and checksum are unknown. |
| `ImageBind-main/.checkpoints/imagebind_huge.pth` | [Meta ImageBind](https://github.com/facebookresearch/ImageBind) · [ImageBind Huge checkpoint](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth) | The trainer checks this location before constructing ImageBind. Compatibility with the original local source revision and file has not been verified. |

Consult each provider's terms before use. The upstream files supply neither
the project-specific ViT Python module nor any BirdPro-trained parameters.
The optional FG-CLIP comparisons require their own model and processor assets.

## Audio teacher

[Stage 2](scripts/02_pretrain_audio_teacher_distill.sh) reads a **separate**
clean-audio classifier at the following path beneath `$BIRDPRO_CODE_ROOT/`.

```text
ImageBind-main/output_imagebind_audio_single/ImageBind_Audio_Single_checkpoint.pth
```

There is no verified public download for this teacher. ImageBind Huge initializes
the backbone and cannot supply the trained classifier. Check the teacher's
class order against the student manifest. If the class counts differ, the
[loader](src/train_imagebind_fgclip_fusion_distill.py) also needs the teacher's
recorded `split_manifest` to align the classifier rows. The [audio baseline wrapper](scripts/21_imagebind_audio_only.sh)
delegates to an external script, so this checkout alone cannot rebuild that teacher.

## Stage checkpoints

These are the **default paths relative to the repository**. The visual and
audio files are local pretraining outputs used to initialize parts of the
fusion model. None of them is a final paper model.

| Producer | Expected file | Consumer |
| --- | --- | --- |
| [01](scripts/01_pretrain_visual_ofm_vce.sh) | `weights/V/stage1_pretrain_visual_ofm_vce_audio32/Stage1_Visual_OFM_VCE_checkpoint.pth` | Script 10, or `VISUAL_STAGE1_VARIANT=video` in 13 |
| [01a](scripts/01a_pretrain_visual_vce_noflow.sh) | `weights/V/stage1_pretrain_visual_vce_noflow_audio32/Stage1_Visual_VCE_NoFlow_checkpoint.pth` | `noflow` variant |
| [01b](scripts/01b_pretrain_visual_ofm_vce_frame.sh) | `weights/V/stage1_pretrain_visual_ofm_vce_frame_audio32/Stage1_Visual_OFM_VCE_Frame_checkpoint.pth` | Script 13 by default (`frame`) |
| [01c](scripts/01c_pretrain_visual_ofm_vce_softgate.sh) | `weights/V/stage1_pretrain_visual_ofm_vce_softgate_audio32/Stage1_Visual_OFM_VCE_SoftGate_checkpoint.pth` | `softgate` variant |
| [02](scripts/02_pretrain_audio_teacher_distill.sh) | `weights/A/stage2_pretrain_audio_teacher_audio32/Stage2_Audio_Teacher_Distill_checkpoint.pth` | Audio student for 10 and 13 |

Scripts 10 and 13 accept `VISUAL_PRETRAIN_CKPT` and `AUDIO_PRETRAIN_CKPT` for
existing files. In 13 an explicit visual path selects the `custom` output tag.
The [stage resolver](scripts/_finetune_stage3_common.sh) can **launch pretraining**
if inputs are missing. Check paths before starting a job.

## Fusion outputs and retention

With the default initialization, these are the possible output paths.

```text
output/stage3_finetune_ofm_acaf_vce_audio32/Stage3_OFM_ACAF_VCE_Finetune_checkpoint.pth
output/stage3_ours_main_frame_audio32/Stage3_Ours_Main_Frame_checkpoint.pth
```

- [10](scripts/10_finetune_main_ofm_acaf_vce.sh) writes the first path on a score improvement.
- [13](scripts/13_finetune_ours_main.sh) uses the second. By default its cleanup removes a newly created final file and auto-generated initializers. Set `KEEP_CKPT=1` for this wrapper to retain them.
- **Use a separate checkout for comparisons.** Some scripts disable saving or remove the target file on exit, including pre-existing files. For example, [42](scripts/42_mismatch_ours.sh) has an unconditional exit trap even with `KEEP_CKPT=1`.

No final checkpoint has been identified for the published numbers. See
[validation and model selection](docs/reproduction.md#validation-and-model-selection)
before comparing runs.
