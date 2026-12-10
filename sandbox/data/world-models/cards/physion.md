# Physion: physical prediction in humans and machines (wmbench data card)

## What it is and where it comes from

Physion (Bear et al., arXiv 2106.08261; corpus key arxiv-2106.08261) measures whether a model can predict how a physical scene will unfold, compared with people on the same stimuli. Repository: https://github.com/cogtoolslab/physics-benchmarking-neurips2021; site https://physion-benchmark.github.io/. Eight scenarios: collide, contain, dominoes, drape, drop, link, roll, support.

## Task and size

Object Contact Prediction: will the agent object and the patient object touch by the time everything comes to rest? The test set has 150 stimuli per scenario, 1,200 in total, balanced between contact and no-contact outcomes. Download PhysionTest-Core (270 MB): https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/Physion.zip. Training sets have about 2,000 dynamics stimuli and 1,000 readout stimuli per scenario.

## Metric and human baseline

Proportion correct. Humans: 0.71 across all scenarios (800 participants recruited, 112 excluded). The paper does not state a chance level; because outcomes are balanced, a constant guess scores 0.5, which is an inference, not a quoted number.

## License

MIT; the paper's appendix A.8 states MIT covers code and data. In wmbench: wb.benchmark("physion").
