# ![BirdPro / ACF-Net](docs/birdpro-banner.webp)

<h3 align="center">
  <a href="https://arxiv.org/abs/2608.25520">Asymmetric Cross-Modal Fine-Grained Visual Categorization:<br>ACF-Net and the BirdPro Benchmark</a>
</h3>

<p align="center">
  Bohan Deng &nbsp;·&nbsp; Shuo Ye &nbsp;·&nbsp; Zitong Yu &nbsp; &nbsp; <strong>PRCV&nbsp;2026&nbsp;accepted</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25520"><img src="docs/links/paper.svg" alt="Paper on arXiv, 2608.25520" width="132"></a>
  <a href="docs/demo/birdpro-demo.mp4?raw=1"><img src="docs/links/demo.svg" alt="Watch the 27-second demo" width="132"></a>
  <a href="docs/reproduction.md"><img src="docs/links/guide.svg" alt="Run guide" width="132"></a>
  <a href="MODEL_WEIGHTS.md"><img src="docs/links/weights.svg" alt="Model weights" width="132"></a>
</p>

## One species, two observations

A video of a barn swallow in flight can be paired with a call recorded from
**another barn swallow at a different time**. BirdPro links the two by species.
The task is to identify the species without assuming the call matches a visible movement.
The benchmark covers **194 species**, **11,965 videos** and **1,919 audio recordings**.

[![Watch the barn swallow demo. A 2024 video is paired with a 2026 call, then replayed alongside its motion map.](docs/demo/preview.webp)](docs/demo/birdpro-demo.mp4?raw=1)

<p align="center">
  <a href="docs/demo/birdpro-demo.mp4?raw=1"><strong>▶ Watch the demo with sound</strong></a>
  &nbsp; 27 s · MP4 &nbsp; &nbsp;
  <a href="docs/demo/README.md">Worked example &amp; media credits</a>
</p>

The demo uses independent field recordings outside BirdPro. It shows motion
computed on the CPU and a fusion example with synthetic scores. No trained
checkpoint was used.

## How ACF-Net identifies a species

![Optical flow guides the visual encoder. ACAF combines video and audio predictions according to their uncertainty.](docs/acf-net-flow.svg)

**ACF-Net** uses optical flow to emphasize motion in the video (**OFGM**).
When one classifier is less certain about the species, **ACAF** can give more
weight to the other classifier's prediction. [See the full architecture in Figure 2.](https://arxiv.org/html/2608.25520v1#S3.F2)

<details>
<summary><strong>Find OFGM, ACAF and VCE in the code</strong></summary>

The paper names OFGM and ACAF as the two main modules. The scripts keep some older names.

| Term | Where to look |
| --- | --- |
| **OFGM** · Optical Flow-Guided Motion | Scripts use `OFM`. Follow `--use_flow_spatial_mask` to [`_build_flow_masks` and `_mask_frames_with_flow_guides`](src/train_imagebind_fgclip_fusion_baseline.py). Mask modes vary between scripts. |
| **ACAF** · Asymmetric Cross-Modal Adaptive Fusion | [Script 13](scripts/13_finetune_ours_main.sh) uses `uncertainty_weighted` with entropy. [`compute_dynamic_fusion_logits`](src/train_imagebind_fgclip_fusion_baseline.py) weights the visual and audio logits. |
| **VCE** · Visual Concept Embedding | This is an implementation name for the concept-query head. [`VisualConceptHead`](src/train_imagebind_fgclip_fusion_vce.py) uses learnable queries over tokens. Some runs enable audio queries with `--use_audio_vce`. |

`--use_ogm_v2` controls gradient modulation and `--audio_proto_loss_weight`
controls a training loss. Check the fusion strategy separately.

</details>

## What can I run?

**With Python 3 alone**, you can inspect the five [manifest files](manifests/)
and [relocate a copy](docs/reproduction.md#relocate-a-manifest) without the media.

**Data and trained weights are not publicly distributed here.** If you already
have `BirdPro.zip`, [check it against the tracked split](docs/reproduction.md#check-birdprozip)
before extracting it. The [five archived checkpoints](MODEL_WEIGHTS.md#archived-checkpoints)
include two visual initializers, one audio student and two fusion models.
The clean-audio teacher is missing and no checkpoint has been verified against
the published scores.

<details>
<summary><strong>Check the availability of code, data and weights</strong></summary>

| Component | Available | Still required |
| --- | --- | --- |
| Code | [Training and validation code](src/), [stage scripts](scripts/) and [Python dependencies](requirements.txt) | Compatible external source trees, including the ViT implementation, and the original environment versions |
| BirdPro data | [Paper counts](https://arxiv.org/html/2608.25520v1#S4.T1) and a [ZIP path checker](scripts/check_birdpro_archive.py) | Access to the media, precomputed flow and metadata |
| Manifests | [Five CSVs](manifests/) covering the default and legacy splits, excluded classes, a mismatch split and its mapping | Machine-specific media paths must be [relocated](docs/reproduction.md#relocate-a-manifest) before use |
| Backbone weights | [Upstream ViT and ImageBind sources](MODEL_WEIGHTS.md#backbone-weights) | No bundled weights or verified identifiers for the exact files used in the paper |
| Audio teacher | [Distillation code](src/train_imagebind_fgclip_fusion_distill.py) | Clean-audio classifier for stage 2 |
| Trained checkpoints | [Filename and stage mapping](MODEL_WEIGHTS.md#archived-checkpoints) | Access to the weights and confirmation of the paper checkpoint |

</details>

[**Training guide**](docs/reproduction.md#training-entry-points) &nbsp;·&nbsp;
[Validation and model selection](docs/reproduction.md#validation-and-model-selection) &nbsp;·&nbsp;
[Checkpoint retention](MODEL_WEIGHTS.md#fusion-outputs-and-retention)

## Inspect the split without a GPU

From the repository root, run the following command. It reads only the CSV.

```bash
python3 scripts/91_manifest_stats.py --manifest manifests/av_train_val_manifest_audio_3_2.csv
```

| CSV split | Video rows | Audio rows | Video groups | Audio groups | Effective pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 10,054 | 1,531 | 1,061 | 1,531 | 6,022 |
| `val` | 1,911 | 388 | 235 | 388 | 470 |

The loader pairs each audio group with up to four same-species video groups
during training. Validation uses all same-species group combinations.

> **Comparing with the paper**
>
> The counts agree with [Table 1](https://arxiv.org/html/2608.25520v1#S4.T1).
> The script prints `Test(val)` as an alias for `val`. Matching totals alone
> cannot confirm the paper's exact split. [Section 4.2](https://arxiv.org/html/2608.25520v1#S4.SS2)
> specifies six frames per video. Scripts `10` and `13` default to four and use
> different checkpoint selection rules.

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
