# IntPhys: intuitive-physics violation-of-expectation benchmark (wmbench data card)

## What it is and where it comes from

IntPhys (Riochet et al., arXiv 1803.07616; corpus key arxiv-1803.07616) tests whether a model is surprised by physically impossible events, the violation-of-expectation method from infant cognition. The site is https://intphys.cognitive-ml.fr/. Three blocks test three concepts: O1 object permanence (objects do not pop in or out of existence), O2 shape constancy (objects keep their shape), O3 spatio-temporal continuity (trajectories are continuous). Each block has 18 conditions: object visible or occluded, times 1, 2 or 3 objects, times 3 motion types.

## Size and splits

Training set: 15,000 videos of possible events only, about 7 s each at 15 fps, 21 hours in total. Test and dev counts differ between sources: the paper states 3,600 test movies and 360 dev movies per block; the site's description page states 3.6K test clips per block and 216 dev clips in total; the download page lists 1,080 test scenes and 30 dev scenes per block. Cite the source whose count you use.

## Metric, chance and human baseline

Relative error L_R compares possible and impossible clips within each matched quadruplet; absolute error L_A = 1 - AUC over all clips. Chance is 0.5 (the site notes the relative error of null submissions was corrected to 0.5). Human error rates from 540 Amazon Mechanical Turk participants, visible then occluded: O1 18% and 30%, O2 22% and 30%, O3 28% and 47%. Garrido et al. 2025 (corpus key arxiv-2502.11831) report 98% zero-shot pairwise accuracy for V-JEPA on IntPhys.

## License

Dataset: Creative Commons Attribution 4.0 (CC-BY-4.0), per the download page. The generation code (github.com/bootphon/intphys) is GPL-3.0; the test-set generation code is private. In wmbench: wb.benchmark("intphys").
