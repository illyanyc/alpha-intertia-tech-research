# IEEE 14-bus system (gridbench data card)

## What it is and where it comes from

The IEEE 14-bus test case (1962, from the University of Washington power systems test case archive in IEEE Common Data Format) has 14 buses, 20 branches, two generators and three synchronous condensers. Network and dispatch come from MATPOWER case14.m (MATPOWER commit b6c85b0323d20fb801cab3377c803a285d730847; public-source test data distributed with MATPOWER, whose code is BSD-3-Clause). Machine data come from the OpenIPSL IEEE14 example (OpenIPSL/Examples/IEEE14, commit 982f5ea6b069e087b5d898359b959edf9c144e9e, BSD-3-Clause). The notebook sandbox ships it as gridbench case ieee14 on a 100 MVA base at 60 Hz.

## Loads and dispatch

Total load 259.0 MW and 73.5 MVAr. Loads (MW, MVAr): bus 2 21.7, 12.7; bus 3 94.2, 19.0; bus 4 47.8, -3.9; bus 5 7.6, 1.6; bus 6 11.2, 7.5; bus 9 29.5, 16.6; bus 10 9.0, 5.8; bus 11 3.5, 1.8; bus 12 6.1, 1.6; bus 13 13.5, 5.8; bus 14 14.9, 5.0. Bus 9 has a 19 MVAr shunt capacitor. Generators: bus 1 (swing) 232.4 MW at 1.06 pu, bus 2 40 MW at 1.045 pu; synchronous condensers at bus 3 (1.01 pu), bus 6 (1.07 pu) and bus 8 (1.09 pu) produce no real power.

## Machine data (machine base)

Bus 1: 615 MVA, H = 5.148 s, xd = 0.8979, xq = 0.646, x'd = 0.2998, T'd0 = 7.4 s, Ra = 0. Buses 2 and 3: 60 MVA, H = 6.54 s, xd = 1.05, xq = 0.98, x'd = 0.185, x'q = 0.36, T'd0 = 6.1 s, T'q0 = 0.3 s, Ra = 0.0031. Buses 6 and 8: 25 MVA, H = 5.06 s, xd = 1.25, xq = 1.22, x'd = 0.232, x'q = 0.715, T'd0 = 4.75 s, T'q0 = 1.5 s, Ra = 0.0041. OpenIPSL uses D = 2 on every machine and stores M = 2H.
