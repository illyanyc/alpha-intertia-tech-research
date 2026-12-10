# wmbench synthetic probes: violation-of-expectation clips and an episodic-recall stream (wmbench data card)

## Why synthetic

The notebook sandbox has no network and no GPU, and several benchmark licenses forbid redistribution or training (Something-Something v2, IntPhys 2). wmbench therefore ships two small generators so an epoch can run a falsifiable experiment whose ordering can be compared with the published benchmarks. They are not benchmarks in their own right and no published number comes from them.

## Violation-of-expectation clips

wb.voe_pairs(n, concept, steps=40, width=32, occluder=(0.4, 0.6), noise=0.0, seed) returns matched pairs of clips of one object moving at constant speed along a line behind an occluder. The possible clip keeps the path; the impossible clip violates permanence (the object never comes out) or continuity (it comes out displaced by a jump of 0.15 to 0.25 of the line). Fields: true positions (NaN where the object does not exist), 1-D frames of width pixels (object 1, occluder 0.5), and a visibility mask. Score each clip with a model's surprise (prediction error on visible frames, or a missing expected reappearance), then wb.pairwise_accuracy(score_possible, score_impossible); chance is 0.5, the IntPhys pairwise convention (card wmbench-intphys). wb.shuffled_time(frames) gives the null-model input for permanence: a model that relies on learned dynamics should fall toward chance on it. A continuity jump also moves where the object appears, which no time shuffle hides, so continuity results also report a random-score null.

## Episodic-recall stream

wb.episodic_stream(n_items=64, delays=[1, 8, 64, 512], n_values=16, seed) writes unique keys with random values, one per step, each queried once after its delay. Three memory designs: wb.recall_window(stream, window) is a context window (exact within the window, a guess beyond it); wb.recall_store(stream, capacity) is an exact episodic store with first-in-first-out eviction; wb.recall_matrix(stream, dim, decay=0.98) is a fixed-size associative state that superposes every write and fades older ones, so recall falls with delay through interference and decay. Each returns recall accuracy by delay; chance is 1/n_values. The design question in agenda WM-2 is which combination keeps recall high at long delays for a fixed memory budget.

## Compute

wb.training_flops(params, tokens) = 6 x params x tokens (card wmbench-scaling).

## License

Original code in this repository; this card CC-BY-4.0.
