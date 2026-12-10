# IEEE 9-bus WSCC three-machine system (gridbench data card)

## What it is and where it comes from

The WSCC 9-bus, three-machine system (Anderson and Fouad, Power System Control and Stability) is the smallest standard multi-machine stability benchmark. Network and dispatch come from MATPOWER case9.m (MATPOWER commit b6c85b0323d20fb801cab3377c803a285d730847; public-source test data distributed with MATPOWER, whose code is BSD-3-Clause). Machine data come from the OpenIPSL IEEE9 example (OpenIPSL/Examples/IEEE9, commit 982f5ea6b069e087b5d898359b959edf9c144e9e, BSD-3-Clause), which uses the Anderson and Fouad values. The notebook sandbox ships it as gridbench case ieee9, 100 MVA base, 60 Hz, 345 kV buses.

## Network, loads and dispatch

Nine buses and nine branches. Loads: bus 5 90 MW and 30 MVAr, bus 7 100 MW and 35 MVAr, bus 9 125 MW and 50 MVAr; total 315 MW. Generators: bus 1 (swing) at 1.04 pu, about 71.6 MW after the power flow; bus 2 163 MW at 1.025 pu; bus 3 85 MW at 1.025 pu. Branches (r, x, total b in pu on 100 MVA): 1-4 0, 0.0576, 0; 4-5 0.017, 0.092, 0.158; 5-6 0.039, 0.17, 0.358; 3-6 0, 0.0586, 0; 6-7 0.0119, 0.1008, 0.209; 7-8 0.0085, 0.072, 0.149; 8-2 0, 0.0625, 0; 8-9 0.032, 0.161, 0.306; 9-4 0.01, 0.085, 0.176.

## Machine data (100 MVA machine base)

Bus 1 (hydro, 16.5 kV): H = 23.64 s, xd = 0.146, xq = 0.0969, x'd = 0.0608, x'q = 0.0969, T'd0 = 8.96 s, T'q0 = 0.31 s. Bus 2 (18 kV): H = 6.40 s, xd = 0.8958, xq = 0.8645, x'd = 0.1198, x'q = 0.1969, T'd0 = 6.0 s, T'q0 = 0.535 s. Bus 3 (13.8 kV): H = 3.01 s, xd = 1.3125, xq = 1.2578, x'd = 0.1813, x'q = 0.25, T'd0 = 5.89 s, T'q0 = 0.6 s. Ra = 0 and D = 0 for all three. OpenIPSL stores M = 2H (12.8, 6.02 and 47.28 for its Gen1, Gen2 and Gen3 models, which sit at buses 2, 3 and 1).
