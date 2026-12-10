# IEEE 39-bus New England system (gridbench data card)

## What it is and where it comes from

The IEEE 39-bus system is the 10-machine New England test system: 39 buses, 46 branches, 10 generators, 345 kV, 100 MVA base, 60 Hz. Generator 1 at bus 39 is an aggregate representing the interconnection with the rest of the Eastern Interconnection. Network and dispatch come from MATPOWER case39.m (MATPOWER commit b6c85b0323d20fb801cab3377c803a285d730847), which takes its data from Bills et al. (EEI report RP90-1, 1970), Pai (1989), and Athay, Podmore and Virmani, A Practical Method for the Direct Analysis of Transient Stability, IEEE Trans. PAS-98(2), 1979, doi:10.1109/TPAS.1979.319407. MATPOWER's code is BSD-3-Clause; its case files are public-source test data not covered by that license. The notebook sandbox ships it as gridbench case ieee39. OpenIPSL does not include a 39-bus example.

## Machine data (two-axis model, 100 MVA system base)

From Pai, Energy Function Analysis for Power System Stability (1989), after Athay et al.; all values on the 100 MVA system base. Columns: unit, bus, H (s), x'd, x'q, xd, xq, T'd0 (s), T'q0 (s), xl; Ra = 0 for every unit. Unit 1 bus 39: 500.0, 0.006, 0.008, 0.02, 0.019, 7.0, 0.7, 0.003. Unit 2 bus 31: 30.3, 0.0697, 0.170, 0.295, 0.282, 6.56, 1.5, 0.035. Unit 3 bus 32: 35.8, 0.0531, 0.0876, 0.2495, 0.237, 5.7, 1.5, 0.0304. Unit 4 bus 33: 28.6, 0.0436, 0.166, 0.262, 0.258, 5.69, 1.5, 0.0295. Unit 5 bus 34: 26.0, 0.132, 0.166, 0.67, 0.62, 5.4, 0.44, 0.054. Unit 6 bus 35: 34.8, 0.05, 0.0814, 0.254, 0.241, 7.3, 0.4, 0.0224. Unit 7 bus 36: 26.4, 0.049, 0.186, 0.295, 0.292, 5.66, 1.5, 0.0322. Unit 8 bus 37: 24.3, 0.057, 0.0911, 0.290, 0.280, 6.7, 0.41, 0.028. Unit 9 bus 38: 34.5, 0.057, 0.0587, 0.2106, 0.205, 4.79, 1.96, 0.0298. Unit 10 bus 30: 42.0, 0.031, 0.008, 0.1, 0.069, 10.2, 0.0, 0.0125. No damping coefficients are given.

## Dispatch

Generator outputs in the MATPOWER solved case (MW, voltage setpoint pu): bus 30 250.0 at 1.0499; bus 31 (swing) 677.9 at 0.982; bus 32 650.0 at 0.9841; bus 33 632.0 at 0.9972; bus 34 508.0 at 1.0123; bus 35 650.0 at 1.0494; bus 36 560.0 at 1.0636; bus 37 540.0 at 1.0275; bus 38 830.0 at 1.0265; bus 39 1000.0 at 1.03. Total generation about 6298 MW.

## Loads

Total load 6254.2 MW and 1387.1 MVAr. Loads (MW, MVAr): bus 1 97.6, 44.2; bus 3 322.0, 2.4; bus 4 500.0, 184.0; bus 7 233.8, 84.0; bus 8 522.0, 176.6; bus 9 6.5, -66.6; bus 12 8.53, 88.0; bus 15 320.0, 153.0; bus 16 329.0, 32.3; bus 18 158.0, 30.0; bus 20 680.0, 103.0; bus 21 274.0, 115.0; bus 23 247.5, 84.6; bus 24 308.6, -92.2; bus 25 224.0, 47.2; bus 26 139.0, 17.0; bus 27 281.0, 75.5; bus 28 206.0, 27.6; bus 29 283.5, 26.9; bus 31 9.2, 4.6; bus 39 1104.0, 250.0. MATPOWER's loads differ from Pai's table at buses 1, 9, 12, 20 and 31; gridbench uses MATPOWER's values. Branch impedances and transformer taps are in the gridbench case file and in MATPOWER case39.m.
