# Compute scaling for world models: C ~ 6ND and compute-optimal allocation (wmbench data card)

## Training compute

For a dense transformer with N non-embedding parameters trained on D tokens, training compute is approximately C = 6 N D floating-point operations (Kaplan et al. 2020, arXiv 2001.08361; corpus key arxiv-2001.08361): about 2 N per token for the forward pass and 4 N for the backward pass. wmbench: wb.training_flops(params, tokens). For video, D counts the tokens or patches the model actually processes (for example, spatio-temporal patches after masking); a result must state how frames become tokens and cite the tokenizer.

## Compute-optimal allocation

Hoffmann et al. 2022 (Chinchilla, arXiv 2203.15556; corpus key arxiv-2203.15556) fit L(N, D) = E + A / N^alpha + B / D^beta and find that, for language models, parameters and training tokens should grow in roughly equal proportion with compute. Under the constraint 6 N D = C, minimizing L gives N_opt proportional to C^(beta / (alpha + beta)) and D_opt proportional to C^(alpha / (alpha + beta)); this algebra is the Lean target in epochs/world-models-001.toml. Whether video or multimodal world models follow the same exponents is open (agenda WM-6): exponents for those families must come from cited fits, never from the language-model values.

## Using it

A compute estimate for a prototype states N, D, the tokenization, C = 6 N D, and the hardware price, each with a source. A dollar figure needs a cited GPU price; this card gives none.

## License

This card CC-BY-4.0; values attributed to the cited papers.
