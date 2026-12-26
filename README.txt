Pattern formation in a vegetation-sand model with isotropic and
one-sided fractional transport

Numerical methods and simulations
================================

Each script runs independently with Python 3.11. Install the five packages
in a virtual environment and run the commands from the unpacked directory.

    python -m pip install numpy==2.1.2 scipy==1.14.1 pandas==2.2.3 numba==0.65.0 mpmath==1.3.0

Use --help for options. Keep Python assertions enabled. Each calculation
writes CSV tables and, where appropriate, numerical arrays under results/.
Use --out PATH to choose a different destination before repeating a run.
Only the two seed analyses require external files. The scripts implement
the fits, numerical searches, simulations and error calculations.

Seed dispersal and sand transport
---------------------------------

    python radial_dispersal.py warneke_seed_data.csv

Section 2.1 and S1.1-S1.2. Obtain the field seed table from Warneke et al.
(2022) and save it as warneke_seed_data.csv in its original encoding.
https://doi.org/10.6073/pasta/83dcd48a0d7351acc55b795f307b6f38
The script filters recoveries, fits radial kernels and simulates sector
counts. See results/radial/table1.csv, cells.csv and over_2m.csv.
The 2,000 two-stage bootstrap replicates use seed 20261212. Each of the ten
species-kernel pairs uses a child stream of 20261223 for 10,000 draws.

    python radial_dispersal.py warneke_seed_data.csv --holdout

Table S1. In results/radial/holdout/, summary.csv averages conditional
negative log likelihood over omitted landscape blocks. D denotes Gaussian
diffusion and R denotes Riesz diffusion. The gain is D minus R. folds.csv
reports each split and bootstrap.csv gives 2,000 paired refits per design.
Each resample draws blocks, then mothers within each sampled block. All
copies of an omitted block stay together and enter the mean with their
sampled multiplicity. Draws with just one distinct block are redrawn.
AB_fixed.csv also checks the four-block training set (8, 10, 52, 53N)
against the other four blocks, resampling each side independently. MSE
is the mean squared CDF discrepancy on the 1 cm grid. The random streams
are (20261226, 7, i, j) for i = 0,...,4 in the order AB, AV, CB, LE, SS
and j = 0 for block omission or 1 for the fixed AB split.

    python wind_tunnel.py source.zip

Section 2.2 and S1.3-S1.4. Save the original code appendix ZIP from
Van Den Elzen et al. (2023) as source.zip. The script reads two tables.
https://doi.org/10.5281/zenodo.7793442
    Drop Tube Cleaned Data - Traits and Velocities.csv
    Wind Tunnel Raw Data - Distance and Categorical Data Found Seeds.csv
See results/wind/fits.csv, checks.csv and bootstrap/bootstrap.csv.
The 1,000 maternal bootstraps and 10,000 release samples use streams
(20261223, 320, i) and (20261223, 599, i), respectively, for i = 0, 1, 2
in the order californica, fremontii, glaberrima.

    python wind_tunnel.py source.zip --holdout

Table S3. In results/wind/holdout/, summary.csv averages the two directions
of the maternal split. Within each origin, the first, third, etc. mothers
by numeric ID form the forward training set. folds.csv gives test errors
for pure advection (A) and Feller transport (F), their difference A minus F,
and observed and predicted fractions above the training 90th percentile.
The bias_pp column is the Feller excess in percentage points. The bias_lo
and bias_hi columns in summary.csv refer to the paired two-way mean of
this excess. reduction_pct is 100 times the mean gain divided by mean A.
bootstrap.csv contains 1,000 paired refits per species, resampling whole
mothers within each origin and half. random_splits.csv repeats the analysis
for 100 random allocations of mothers within origins. The streams are
(20261226, 31, i) and (20261226, 32, i), respectively, with i in the same
species order as for the full wind-tunnel fits.
For each species, the console reports the number of optimization starts
used in the two-way refits, including exceptions and nonfinite losses.
A refit requires at least one finite solution.

Both --holdout commands run independently of the full-sample analysis.
Weights are computed separately for fitting and scoring. The lo and hi
columns give the 2.5th and 97.5th percentiles of the paired mean loss
difference across resamples. These are within-study sensitivity ranges.

    python sand_transport.py

Section 2.3 and S2. The script includes two digitizations of 22 stations
in Fig. 3.13 of H. Elbelrhiti, Morphodynamique des barkhanes (2005).
See results/sand/parameters.csv for the fit, predictive_checks.csv for
leave-one-station-out predictions, intervals.csv for volume gradients and
checks.csv for the three pairs of root mean square errors.

Pattern dynamics
----------------

    python pattern_dynamics.py
    python pattern_dynamics.py --stage all --workers 1

Sections 3, 4.1 and S3-S6. The first command computes critical modes,
amplitude coefficients, the two-parameter growth map and the local model
comparison. The second also integrates the PDEs. Select onset, prepared
or random in place of all to run a single group of simulations. The onset
stage measures linear growth. The prepared stage includes stationary
patterns, traveling waves, perturbation tests and wave packets. Random
fields use seeds 20261008 through 20261010 and an additional seed 20261011
for traveling waves. In results/patterns/, directional/ and symmetric/
contain the coefficients. The simulation outputs are under dynamics/.

The prepared and all stages write TableS5.csv and TableS9.csv in dynamics/.
To regenerate these tables from the saved coefficients and seven .npz
records, use the same output directory and run

    python pattern_dynamics.py --stage tables

Table S5 uses the final projections of the three active hexagon modes or
the single stripe mode. The amplitudes in planforms.csv are averages over
the last 10 percent of each run. Table S9 uses N = 96 and dt = 0.03125.
The frequency fit uses the final 35 percent of the unwrapped phase.
The two relative errors use the CGL frequency and its shift from the
critical frequency as denominators. Terminal fields retain the phase drift.

Moving habitat
--------------

    python habitat_controls.py --run
    python habitat_tracking.py --run --workers 1

Section S7.1. The first script estimates the reference wavenumber from the
classical front width without a prevailing wind. It writes the two widths
to results/controls/widths.csv and prints the mean wavenumber. Its rounded
value, 0.8884, is used in the second script.

Section 4.2 and Sections S7.1-S7.3. The second script uses the radial scale
ratio for vegetation and the reference wavenumber for sand. The fitted
inputs are fixed in RADIAL and WIND. AB and AV identify the two orders
near 1.87 and 1.62. Both fractional cases use eta = 0.90 downwind.
At fixed advection, the classical diffusivities are scaled together to
match each fractional front speed in a uniform habitat.

The file front_matching.csv lists the uniform front speeds and the common
diffusivity multiplier for each order and wind setting (Section S7.3).
TableS11.csv gives the three baseline outcomes in each panel of Fig. 12
for c = 0.0145 without a prevailing wind and c = 0.018 and 0.022 downwind.
The speed-matched classical result at c = 0.022 downwind is written to
matched_tracking.csv. These tables are in results/tracking/. Its records/
directory contains vegetation_profiles.npz for Fig. 11 and series.csv for
Fig. 12. Use habitat_tracking.py --analyze PATH with the records/ directory
from a run to recompute the tables.

Both habitat scripts list their settings when called without arguments.
The pattern and tracking simulations can take many hours. Use --workers N
with pattern_dynamics.py or habitat_tracking.py to run concurrent jobs.

MIT License

Copyright (c) 2026 lucaszhoupw

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Scope: project software, documentation and project-generated numerical results.
Third-party source datasets and dependencies are excluded and retain their own terms.
