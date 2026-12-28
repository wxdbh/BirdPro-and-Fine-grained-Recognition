# BirdPro / ACF-Net · Barn swallow demo

[Open the 27-second MP4](birdpro-demo.mp4) · [Paper](https://arxiv.org/abs/2608.25520) · [Repository guide](../../README.md#what-can-i-run)

The film pairs two independent observations of a barn swallow (*Hirundo rustica*).
Both come from public field recordings outside BirdPro. The call need not
coincide with a wingbeat, and the birds need not be the same individual.

## What the film shows

| Time | What to look for |
| --- | --- |
| 0–6 s | A 2024 flight clip plays alongside a separate 2026 recording. The cursor follows the peaks of the recorded audio. |
| 6–12 s | The same flight plays again next to a map of motion between consecutive frames. Brighter pixels indicate larger flow magnitudes within a frame. We computed this illustration with Farnebäck optical flow on the CPU. [OFGM in the paper](https://arxiv.org/html/2608.25520v1#S3.SS1) uses StreamFlow and applies a mask to the RGB frames. |
| 12–18.5 s | An example with three hypothetical classes shows how [ACAF](https://arxiv.org/html/2608.25520v1#S3.SS2) weights the two classifiers. The scores are synthetic. No classifier was run on this footage or audio. |
| 18.5–23.5 s | [Inspect the default CSV](../../README.md#inspect-the-split-without-a-gpu) to check the training and validation pair counts. They describe the manifest and do not establish that it is the exact paper split. |
| 23.5–27 s | Field recording and paper credits. |

## Where the weights come from

In this example, the video logits are `[3, 0, 0]` and the audio logits are
`[0, 0, 0]`. One visual class stands out, while all audio classes tie.
With both temperature and audio scale set to 1, each stream's reliability
is the exponential of its negative entropy. Dividing by the sum of the two
reliabilities gives the weights.

| Stream | Entropy (nats) | Fusion weight |
| --- | ---: | ---: |
| Video | 0.3666 | 67.5% |
| Audio | 1.0986 | 32.5% |

These percentages control how much each stream contributes to the **weighted
sum of logits**. They say nothing about recognition accuracy. The example
uses the entropy path of [`compute_dynamic_fusion_logits`](../../src/train_imagebind_fgclip_fusion_baseline.py).
You can check the arithmetic with the Python standard library.

```python
from math import exp, log

def reliability(logits):
    scores = [exp(x) for x in logits]
    total = sum(scores)
    probabilities = [s / total for s in scores]
    return exp(sum(p * log(p) for p in probabilities))

video = reliability([3, 0, 0])
audio = reliability([0, 0, 0])
total = video + audio
print(f"Video {video / total:.1%}  Audio {audio / total:.1%}")
```

## Media credits

The film and its silent [README preview](preview.webp) use the following
independent sources. The terms below apply to the credited media.

| Source | Use in the demo |
| --- | --- |
| [*Rauchschwalbe in Zeitlupe*](https://commons.wikimedia.org/wiki/File:Rauchschwalbe_in_Zeitlupe.webm) by Vy 73, 2024 · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Flight footage, trimmed, cropped, muted and replayed. Also used to calculate the motion map. |
| [*Barn swallow (Hirundo rustica) in Austria*](https://commons.wikimedia.org/wiki/File:Barn_swallow_%28Hirundo_rustica%29_in_Austria.webm) by Bernhard Thiel, 2012 · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | Close-up, trimmed, cropped and muted. |
| [Barn swallow, 25 April 2026 (WAV)](https://static.inaturalist.org/sounds/1897886.wav) by Jane Concannon, iNaturalist observation 354671044 · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Opening field audio and waveform. |
| [Barn swallow, 15 April 2026 (WAV)](https://static.inaturalist.org/sounds/1861045.wav) by Chase Harris, iNaturalist observation 350040062 · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Second field recording. The two tracks were level-adjusted, crossfaded and trimmed. |

The [homepage illustration](../birdpro-banner.webp) was generated for this project.
Its waveform is decorative. The film uses the field audio listed above.
