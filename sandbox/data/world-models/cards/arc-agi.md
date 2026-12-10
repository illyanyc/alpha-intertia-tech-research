# ARC-AGI-1 and ARC-AGI-2: abstraction and reasoning (wmbench data card)

## What it is and where it comes from

The Abstraction and Reasoning Corpus (Chollet 2019, arXiv 1911.01547; corpus key arxiv-1911.01547) measures skill-acquisition efficiency: each task shows a few input/output grid pairs, and the solver must produce the output grid for a new input. ARC-AGI-2 (arXiv 2505.11831; corpus key arxiv-2505.11831) is the harder successor. Repositories: https://github.com/fchollet/ARC-AGI and https://github.com/arcprize/ARC-AGI-2.

## Size and format

ARC-AGI-1: 400 training and 400 public evaluation tasks (the paper describes 600 evaluation tasks: 400 public plus 200 private). ARC-AGI-2: 1,000 public training tasks (ARC-AGI-1 plus new tasks) and 120 public evaluation tasks. Each task is JSON with typically 3 train pairs and 1 test pair; grids hold integers 0 to 9 and range from 1x1 to 30x30.

## Metric and human baseline

Exact match of the whole output grid, dimensions included. ARC-AGI-1 allows 3 trials per test input; ARC-AGI-2 allows 2 (pass@2). ARC-AGI-2 human testing: 407 participants in 515 sessions; every evaluation task was solved by at least 2 people in 2 attempts or fewer; on average 66% of attempted test pairs were solved. The ARC-AGI-1 paper gives no percentage for humans, only that test-takers solve most tasks on the first try.

## License

Apache-2.0 for both repositories. In wmbench: wb.benchmark("arc-agi").
