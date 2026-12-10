# Something-Something v2: metadata and license (wmbench data card; no data shipped)

## What it is

Something-Something (Goyal et al., arXiv 1706.04261; corpus key arxiv-1706.04261) is a crowd-acted video dataset of everyday actions defined by templates such as "Putting something on top of something", built to require fine-grained understanding of object interactions rather than scene context. Version 2 is the standard frozen-probe benchmark for self-supervised video models (V-JEPA, VideoMAE).

## Size

Version 2: 220,847 videos, 174 labels, 12 fps, 19.4 GB. Splits: train 168,913, validation 24,777, test 27,157 (unlabeled). The paper describes version 1: 108,499 videos in 174 classes. Metric: top-1 accuracy (the paper reports top-1, top-2 and top-5 error).

## License and what we may do

Qualcomm's Data License Agreement - Research Use (28 July 2022), a proprietary license: internal processing solely for non-profit research, no commercial use, no publishing or distributing the licensed data to third parties, and trained models are also restricted to research use. The license has no carve-out for labels, so this pack ships no videos and no label files: only this card and the counts above. Using it needs Illya's decision and registration on Qualcomm's site (https://www.qualcomm.com/developer/software/something-something-v-2-dataset). Published SSv2 numbers can still be cited from papers. In wmbench: wb.benchmark("ssv2").
