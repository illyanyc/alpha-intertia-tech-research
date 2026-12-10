Benchmark grid models and load data for this corpus. Each has a data card in the store (search its key or title) and ships, offline, in the notebook sandbox as the Python package gridbench (NumPy only; `import gridbench as gb` from the working directory).

- Kundur two-area, four-machine (11 buses): `gb.load_case("kundur_two_area")`; card gridbench-kundur-two-area. Loads at buses 7 (967 MW) and 9 (1767 MW).
- IEEE 39-bus New England, 10 machines: `gb.load_case("ieee39")`; card gridbench-ieee39.
- IEEE 9-bus WSCC, 3 machines: `gb.load_case("ieee9")`; card gridbench-ieee9. IEEE 14-bus, 5 machines: `gb.load_case("ieee14")`; card gridbench-ieee14.
- Linear model: `m = gb.classical_model(case, forced_bus=7, zeta=0.05)` linearizes the classical machine model (constant EMF behind x'd, swing equation, constant-impedance loads, no exciters or governors) around the AC power flow; the input is power drawn at forced_bus in pu of 100 MVA. `gb.modes(m)` gives mode frequencies and damping ratios; `gb.frequency_response(m, freqs_hz, "bus_frequency")` and `gb.peak_gain(m, (f1, f2), "bus_frequency")` give |G(jw)| per pu; `gb.state_space(m, "gen_frequency")` returns (A, B, C, D) for a bounded-real LMI. The classical model has almost no damping of its own: declare zeta or damping and cite where it comes from.
- AI load profiles: `gb.training_profile(duration_s, dt_s, p_nominal_mw, seed=...)` (Ko and Zhu TPWRS 2026 training-workload model; card gridbench-ai-load-models), `gb.trapezoid_harmonics(...)`, `gb.spectrum(...)`, `gb.load_models()`.
- Limits: `gb.default_limit()` is the declared default L = 0.036 Hz peak bus-frequency deviation; `gb.limits()["alternates"]` holds 25 MW peak to peak (ATC, NERC Level 2), IESO +/-2.5 MW or 0.25 %, 3 % voltage, Pst 0.35, 5 % minimum damping; card gridbench-amplitude-limit.
- Mode bands and measured North American modes with damping: `gb.mode_bands()`; card gridbench-oscillation-modes; source documents nerc-oscillation-analysis-2019, nerc-forced-oscillation-guideline-2017, nerc-oscillation-trd-2026.
- `gb.sources()` maps every source key to its title, URL and license.

A value is evidence only through a store hit id. This list and the package are not citations; a number a card's inputs use must come from a hit (the data cards state them).
