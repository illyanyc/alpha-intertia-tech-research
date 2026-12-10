# Grid-scale battery (BESS) and ultracapacitor specifications: ratings, response, efficiency, life, cost (gridbench data card)

## What it is and where it comes from

Power and energy ratings, response times, round-trip efficiency, cycle and calendar life, and installed costs for grid-scale lithium-ion battery energy storage (BESS) and ultracapacitors (supercapacitors), as published by U.S. DOE national laboratories. Sources: PNNL, Energy Storage Grand Challenge Cost and Performance Assessment 2022 (PNNL-33283, corpus key pnnl-esgc-cost-performance-2022); PNNL, Energy Storage Technology and Cost Characterization Report, July 2019 (Mongird et al., PNNL-28866, corpus key pnnl-storage-cost-characterization-2019); NREL Annual Technology Baseline 2024, utility-scale battery storage (corpus key nrel-atb-2024-utility-battery); and the DOE/EPRI Electricity Storage Handbook (Sandia SAND2015-1002, corpus key sandia-doe-epri-storage-handbook-2015). Costs are in the dollar year of each report. In the notebook sandbox: gridbench.storage_specs().

## Lithium-ion BESS: installed cost

PNNL 2022 (2021 values): at 100 MW, 4 hours, LFP has the second lowest installed cost at $385/kWh, followed by NMC ($435/kWh). Projected 2021 costs for fully installed 100 MW, 10-hour battery systems: Li-ion LFP ($356/kWh), Li-ion NMC ($405/kWh). The total installed cost divided by rated energy gives $/kWh; divided by rated power it gives $/kW.

PNNL 2019 (2018 values, 2025 in brackets, 4-hour energy-to-power ratio): Li-ion total project cost $469/kWh ($362/kWh) and $1,876/kW ($1,446/kW); energy capacity capital cost 223-323 $/kWh; power conversion system (PCS) 230-470 $/kW; balance of plant 80-120 $/kW.

NREL ATB 2024: costs are developed for a 60 MW BESS with storage durations of 2, 4, 6, 8 and 10 hours; total system cost ($/kW) = battery pack cost ($/kWh) x storage duration (hr) + balance-of-system cost ($/kW). Installed capital cost in $/kWh decreases with duration while system cost in $/kW increases.

## Lithium-ion BESS: performance

- Round-trip efficiency, PNNL 2022 Table 4.4 (2021, 2030): LFP and NMC DC-DC 89.55 %, 91.63 %; AC-AC at the inverter 86.00 %, 88.00 %; AC-AC at the transformer 82.59 %, 84.52 % (inverter and transformer each assumed (0.98)^2). NREL ATB 2024 assumes a round-trip efficiency of 85 %. PNNL 2019: Li-ion system round-trip efficiency 0.86, annual RTE degradation 0.50 %.
- Response time, PNNL 2019: 1 sec for every battery technology, limited by the PCS; the DC response time is on the order of several milliseconds for most batteries, and PCS limitations could extend the response time by an additional 1-13 seconds. A one-second response to rated power corresponds to a ramp of about 100 % of rated power per second.
- Cycle life, PNNL 2022 Table 4.2: LFP 4,800 cycles to end of life at 100 % depth of discharge (3,840 DOD-corrected); NMC 3,040 (2,432). PNNL 2019: Li-ion 3,500 cycles at 80 % depth of discharge, 10-year life.

## Ultracapacitors (supercapacitors)

PNNL 2019, section 4.3.11: ultracapacitor costs were in the range of $160/kW from a vendor for a 1 MW system (energy content not disclosed), and $240/kW and $401/kW from another vendor for a 1 MW, 7.43 kWh system and a 1 MW, 12.39 kWh system. A nominal fixed O&M cost of $1/kW-yr was assigned, with variable costs of $0.0003/kWh. Flywheels and ultracapacitors have cycle lives above 200,000, because chemical degradation is not an issue; capacitors are typically quoted with a lifespan of at least 20 years, some as long as 40 years. Cycled between its maximum voltage and half of it, an ultracapacitor delivers 75 percent of its energy content (non-aqueous cells: 2.70 V to 1.35 V). On an annualized basis ultracapacitors have the lowest $/kW cost of the technologies compared, and are approximately one hundred times as costly as battery storage per kWh (over $14,000/kWh-yr). The DOE/EPRI handbook lists high-power supercapacitors among the storage technologies it compares, and describes a WECC study in which an ultracapacitor-based energy storage system with a grid-tied inverter was modeled in PSLF to damp inter-area oscillations.

## Data-center power smoothing and UPS batteries

No openly licensed source found here publishes numeric data-center smoothing-storage or UPS-battery parameters (power, energy, ramp rate). Power Stabilization for AI Training Datacenters (arXiv 2508.14318, CC BY-NC-SA 4.0, corpus key arxiv-2508.14318) gives the design qualitatively: utilities specify ramp-up and ramp-down rates (MW/s) and a dynamic power range; GPU firmware can enforce ramp rates and a minimum power floor; rack-level energy storage that charges in low-power communication phases and discharges in compute phases is the preferred placement, because AC-DC converters already sit at the rack; covering slow ramps would need very large capacitance; very large training deployments should also consider BESS. PNNL 2022 (section 4.2.4.1) notes that in uninterruptible power source (UPS) applications lead-acid batteries are kept fully charged, which drops their calendar life to 5 years at 25 °C.

## Using these numbers

A buffer that removes a periodic swing of amplitude a MW at period T s needs at least a MW of converter power and a T/(2 pi) MWs of usable energy per cycle for a sinusoid (more with harmonics and losses); an ultracapacitor sized for seconds is limited by energy, a BESS by response time and cycle life. State which source and dollar year a cost comes from.
