# Typical oscillation frequencies and damping (gridbench data card)

## Mode bands used by utilities

Dominion Energy asks power-electronic-interfaced large loads above 50 MW to minimize signal injection in four critical bands: 0.01 to 0.5 Hz for Eastern Interconnection inter-area modes, 0.5 to 0.8 Hz for sub-regional area modes, 0.8 to 2 Hz for local modes, and 5 to 55 Hz for sub-synchronous modes (as summarized in the CAISO Large Loads Technical Requirements working-group deck of 10 March 2026; corpus key caiso-large-loads-technical-requirements-2026). Other utilities in the same deck prohibit negative damping from large loads across 0.1 to 55 Hz.

## Measured inter-area modes in North America

NERC's Interconnection Oscillation Analysis (July 2019; corpus key nerc-oscillation-analysis-2019) lists the dominant modes seen in event ringdowns, with frequency range and average damping ratio. Eastern Interconnection: NE-S 0.16 to 0.22 Hz, 9.70 %; NW-S 0.29 to 0.32 Hz, 16.45 %; NE-NW-S 0.23 to 0.24 Hz, 12.80 %. Texas (ERCOT): N-SE 0.62 to 0.73 Hz, 9.26 %. Western Interconnection: North-South Mode A 0.37 to 0.42 Hz, 12.71 %; North-South Mode B 0.24 to 0.27 Hz, 13.525 %. NERC notes that a mode with damping above 10 % is well damped, that damping below 10 % does not by itself mean poor damping, and that damping criteria are set in each Reliability Coordinator's system operating limit methodology.

## Forced oscillations that reached inter-area modes

NERC's large-load white paper (July 2025; corpus key nerc-large-loads-whitepaper) recounts a 2019 forced oscillation from a Florida steam turbine with an amplitude of 200 MW at 0.25 Hz. The Eastern Interconnection has an inter-area mode near 0.25 Hz that is excitable from Florida, so oscillations as large as 50 MW were seen in New England; the event lasted 18 minutes. The same paper describes a 2023 Midwest data center whose power electronics perturbed the system once per second, producing a 1 Hz forced oscillation with a well-damped 11 Hz ringdown, and states that forced oscillations at modal frequencies carry heightened reliability risk. NERC's Reliability Guideline on forced oscillation monitoring and mitigation (2017; corpus key nerc-forced-oscillation-guideline-2017) and its 2026 technical reference document on oscillation monitoring and mitigation (corpus key nerc-oscillation-trd-2026) describe detection, source location and mitigation.

## Damping as a design margin

A minimum damping ratio of 5 % is a common planning margin for electromechanical modes (for example arXiv 1701.02036 in the corpus calls a 6.34 % inter-area mode acceptable because it exceeds the 5 % damping margin). Benchmark models in the classical form have almost no damping of their own, so a notebook must declare one (gridbench.classical_model accepts zeta, applied in proportion to inertia) and say which source the value rests on.
