# IntPhys 2: intuitive physics in complex synthetic scenes (wmbench data card)

## What it is and where it comes from

IntPhys 2 (Bordes et al., arXiv 2506.09849; corpus key arxiv-2506.09849) is a violation-of-expectation benchmark rendered in complex synthetic environments. It tests four concepts: permanence, immutability, spatio-temporal continuity, and solidity. Repository: https://github.com/facebookresearch/IntPhys2; dataset: https://huggingface.co/datasets/facebook/IntPhys2.

## Size and splits

Debug: 5 scenes, 60 videos. Main: 253 scenes, 1,012 videos, split into Easy, Medium and Hard. Held-Out: 86 scenes, 344 videos, metadata withheld and scored on the leaderboard at https://huggingface.co/spaces/facebook/physical_reasoning_leaderboard.

## Metric, chance, humans and models

Possible-versus-impossible accuracy; chance is 50%, and the abstract states that most models perform at chance. Table 2: humans 96.44% on Main and 92.44% on Held-Out; the best model, V-JEPA 2-h, 57.51% on Main and 56.40% on Held-Out. The gap between humans and the best self-supervised video model is about 39 points on Main.

## License

CC-BY-NC-4.0. LICENSE.md also limits use to evaluation purposes and prohibits generative-AI uses, so IntPhys 2 is a test set only: never a training set for a model this lab proposes. Not shipped in wmbench; metadata via wb.benchmark("intphys2").
