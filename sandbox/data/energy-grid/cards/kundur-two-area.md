# Kundur two-area four-machine system (gridbench data card)

## What it is and where it comes from

The Kundur two-area system is the standard benchmark for inter-area oscillations: two identical areas, each with two 900 MVA generating units, joined by a weak 220 km double-circuit 230 kV tie. Data source: P. Kundur, Power System Stability and Control (McGraw-Hill, 1994), Example 12.6, as implemented in the OpenIPSL Modelica library (OpenIPSL/Examples/TwoAreas, commit 982f5ea6b069e087b5d898359b959edf9c144e9e). OpenIPSL is distributed under the BSD-3-Clause license (Copyright (c) 2016-2026 Luigi Vanfretti, ALSETLab and contributors). The notebook sandbox ships the same data as gridbench case kundur_two_area (import gridbench; gridbench.load_case("kundur_two_area")), on a 100 MVA system base at 60 Hz.

## Network

Eleven buses. Buses 1 to 4 are the 20 kV generator terminals; buses 5 to 11 are 230 kV. Each unit connects through a 20/230 kV step-up transformer with reactance 0.15 pu on 900 MVA (0.016667 pu on 100 MVA): 1-5, 2-6, 3-11, 4-10. Line parameters per km on 100 MVA and 230 kV: r = 0.0001 pu/km, x = 0.001 pu/km, b = 0.00175 pu/km. Line lengths: 5-6 25 km, 6-7 10 km, 7-8 110 km (two circuits), 8-9 110 km (two circuits), 9-10 10 km, 10-11 25 km. Area 1 holds buses 1, 2, 5, 6, 7; area 2 holds buses 3, 4, 9, 10, 11; bus 8 is the tie midpoint.

## Loads and dispatch

Bus 7 load: 967 MW and 100 MVAr, with a 200 MVAr shunt capacitor. Bus 9 load: 1767 MW and 100 MVAr, with a 350 MVAr shunt capacitor. Dispatch: G1 700 MW at 1.03 pu, G2 700 MW at 1.01 pu, G3 (swing, bus 3) 1.03 pu at -6.8 degrees, G4 700 MW at 1.01 pu. Area 1 exports about 400 MW to area 2 over the tie. The gridbench power flow reproduces the textbook operating point: G3 delivers 719.1 MW, and reactive outputs are 185.0, 234.6, 176.0 and 202.1 MVAr for G1 to G4.

## Machine data

All four units are rated 900 MVA, 20 kV; values in pu on the machine base. xd = 1.8, xq = 1.7, xl = 0.2, x'd = 0.3, x'q = 0.55, x''d = 0.25, x''q = 0.25, Ra = 0.0025, T'd0 = 8.0 s, T'q0 = 0.4 s, T''d0 = 0.03 s, T''q0 = 0.05 s. Inertia constant H = 6.5 s for G1 and G2 and H = 6.175 s for G3 and G4. Kundur's damping coefficient KD = 0; OpenIPSL's GENSAL machines use D = 0.02 on G1 and G2 and D = 0 on G3 and G4. On the 100 MVA system base, H becomes 58.5 s (G1, G2) and 55.575 s (G3, G4) and x'd becomes 0.0333 pu.

## Modes the benchmark is known for

The system has one inter-area mode, in which area 1 swings against area 2, and two local modes, one within each area. Its inter-area damping depends on excitation and stabilizer settings. One study in the corpus (arXiv 1701.02036) reports the least-damped mode of the base case as an inter-area mode at 0.60 Hz. A notebook can compute the modes of a declared model with gridbench.classical_model and gridbench.modes; those computed values are model outputs, not evidence.
