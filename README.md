# BirdPro / ACF-Net

[**Asymmetric Cross-Modal Fine-Grained Visual Categorization: ACF-Net and the BirdPro Benchmark**](https://arxiv.org/abs/2608.25520)

Bohan Deng, Shuo Ye, Zitong Yu · **PRCV 2026 accepted** · [Method diagram (Fig. 2)](https://arxiv.org/html/2608.25520v1#S3.F2)

BirdPro pairs video and audio **by bird species**. A video of one bird can be paired
with a recording of another bird of the same species, made at a different time.
The task is to identify the species without assuming that a call lines up with a
visible movement. ACF-Net uses optical flow to emphasize motion in the video,
then weights the two classifiers' predictions according to their uncertainty.

## What can I run?

**A fresh clone supports manifest inspection and path relocation with Python 3.**
Training ACF-Net and reproducing the paper's evaluation require additional files.

| Component | What is available | What is missing |
| --- | --- | --- |
| Code | [Training and validation code](src/), [stage scripts](scripts/) and [Python dependencies](requirements.txt) | Matching external source trees, including the ViT implementation, and a pinned environment |
| BirdPro data | The paper describes 11,965 videos and 1,919 recordings across 194 species | Media, precomputed optical flow and alignment metadata for training or validation |
| Manifests | [Five CSVs](manifests/) covering the default and legacy splits, excluded classes, a mismatch split and its mapping | The media paths are machine-specific. [Relocate a copy](docs/reproduction.md#relocate-a-manifest) before use. |
| Backbone weights | [Upstream ViT and ImageBind sources](MODEL_WEIGHTS.md#backbone-weights) | No bundled weights or verified identifiers for the exact files used in the paper |
| Audio teacher | [Distillation code](src/train_imagebind_fgclip_fusion_distill.py) | The clean-audio teacher required by stage 2 |
| Trained checkpoints | [Expected filenames and stage dependencies](MODEL_WEIGHTS.md#stage-checkpoints) | Visual and audio initializers for fusion, and the final paper checkpoint for evaluation |

## Inspect the split without a GPU

From the repository root, run this standard-library command. It reads the CSV
without opening any video, audio or model file.

```bash
python3 scripts/91_manifest_stats.py --manifest manifests/av_train_val_manifest_audio_3_2.csv
```

| CSV split | Video rows | Audio rows | Video groups | Audio groups | Effective pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 10,054 | 1,531 | 1,061 | 1,531 | 6,022 |
| `val` | 1,911 | 388 | 235 | 388 | 470 |

The loader groups video segments and pairs each audio group with up to four
same-class video groups during training. Validation uses all same-class group
combinations. The counts agree with [Table 1](https://arxiv.org/html/2608.25520v1#S4.T1).
The CSV calls the second split `val`, and the statistics script prints `Test(val)`
as an alias. Matching totals alone cannot establish which files or checkpoint
produced the paper's results.

## From the paper to the code

| Paper or script term | Where to look |
| --- | --- |
| **OFGM** · Optical Flow-Guided Motion | Scripts use the older label `OFM`. Follow `--use_flow_spatial_mask` to [`_build_flow_masks` and `_mask_frames_with_flow_guides`](src/train_imagebind_fgclip_fusion_baseline.py). Mask modes vary between scripts. |
| **ACAF** · Asymmetric Cross-Modal Adaptive Fusion | [Script 13](scripts/13_finetune_ours_main.sh) uses `uncertainty_weighted` with entropy. [`compute_dynamic_fusion_logits`](src/train_imagebind_fgclip_fusion_baseline.py) weights the visual and audio logits. |
| **VCE** · Visual Concept Embedding | This is an implementation name for the concept-query head. [`VisualConceptHead`](src/train_imagebind_fgclip_fusion_vce.py) uses learnable queries over tokens. Some runs also enable audio queries with `--use_audio_vce`. |

The paper names OFGM and ACAF as the two main modules. In the scripts,
`--use_ogm_v2` controls gradient modulation and `--audio_proto_loss_weight`
controls a training loss. Check the fusion strategy separately.

**Before training**, read the [setup, entry points and evaluation guide](docs/reproduction.md).
For example, [Section 4.2](https://arxiv.org/html/2608.25520v1#S4.SS2) specifies six
sampled frames per video. The `10` and `13` wrappers default to four and use
different checkpoint selection rules. Neither script is a verified paper recipe.

## Citation

```bibtex
@article{deng2026acfnet,
  title   = {Asymmetric Cross-Modal Fine-Grained Visual Categorization: {ACF-Net} and the {BirdPro} Benchmark},
  author  = {Deng, Bohan and Ye, Shuo and Yu, Zitong},
  journal = {arXiv preprint arXiv:2608.25520},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.25520}
}
```
