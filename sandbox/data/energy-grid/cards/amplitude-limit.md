# Declared default amplitude limit L (gridbench data card)

## The default

No standard sets a limit on the amplitude of a forced oscillation at every bus. For bound and buffer-sizing studies on this corpus, the declared default limit is L = 0.036 Hz (36 mHz) on the steady-state peak bus frequency deviation, an amplitude rather than a peak-to-peak value, at every bus of the declared model under the periodic load forcing. The basis: the CAISO Large Loads Technical Requirements working group (10 March 2026; corpus key caiso-large-loads-technical-requirements-2026) says a per-minute ramp limit on large data-center loads may be required to manage regulation needs and to limit frequency excursions beyond the deadband of plus or minus 36 mHz. This is a modeling choice made for the corpus, not a requirement of CAISO or any other entity. In gridbench it is gridbench.default_limit().

## Published load-side limits (alternates)

ATC's Transmission System Planning Criteria, section 9, require repetitive changes in a large load's active power to stay below 25 MW over any 5 s interval, limit any change above 50 MW to 0.5 MW/s, and forbid steps above 25 MW (CAISO deck). NERC's aggregated report on its Level 2 large-load recommendation (corpus key nerc-level2-large-load-aggregated-2025) lists, among utility design requirements, limiting the peak-to-peak active power oscillation to 25 MW. The IESO's Technical Requirements for Large Computational Loads (May 2026; corpus key ieso-large-computational-loads-2026), section 6.4, allow no periodic power oscillation at the point of interconnection in the sub-synchronous band above the lesser of plus or minus 2.5 MW or plus or minus 0.25 % of the project's nominal power, unless the applicant's load profile is assessed; section 6.3 forbids net negative damping in that band. Southern Company limits ramps to 20 MW/min, and the median 4 to 6 s change to the higher of 1 MW or 1 % of maximum load (CAISO deck).

## Published voltage and power-quality limits (alternates)

Dominion Energy limits instantaneous voltage fluctuation caused by a customer to 3 %. One utility caps a facility's flicker contribution at Pst = 0.35 and Plt = 0.25 (IEEE 1453 definitions) and frequent rapid voltage changes at 0.025 pu; ATC adopts IEEE 1453 flicker limits and voltage-step limits of typically 3 %, 5 % under outages (all as summarized in the CAISO deck).

## Using L

A bus-response limit turns into a load-side limit through the network gain: if the worst-bus gain over the forcing band is g Hz per MW, a sinusoidal swing of amplitude a MW stays within L when g a <= 0.036 Hz. A load-side limit (25 MW peak to peak, or the IESO value) is checked directly on the smoothed load profile. A result should state which L it used.
