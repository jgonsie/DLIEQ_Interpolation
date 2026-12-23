# DLIEQ_Interpolation

Code of the paper

> J. González-Sieiro, J. Crespo-Pose, M. Cordeiro-Costas, P. Eguía-Oller, E. Granada-Álvarez,
> J. R. Fernández. *Spatiotemporal reconstruction of indoor environmental quality variables from a
> real distributed network of electrically autonomous sensors using deep learning*. Electronic
> Research Archive.

The readings of a network of 16 sensors (temperature, relative humidity and CO2) are reconstructed
at the sites and times without data. Four networks, which combine two prediction heads (fully
connected, FC, and DeepONet) and two encoders of the active sensors (FFNN and GCNN), are compared
with spatial interpolators, a ridge regression and temporal references.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# copy the data files to data/ (see data/README.md)
python main.py --quick      # functional test; its results are meaningless
python main.py              # complete study
```

`main.py` is the only script. It runs these stages in order; `--stages` and `--variables` select
some of them.

| Stage | Content | Paper |
|---|---|---|
| `preprocess` | curated data set from the raw records; skipped if the curated files exist | Section 2 |
| `joint` | joint interpolation: baselines and 4 networks × 5 random seeds | Section 5.1 |
| `strict` | strict spatial extrapolation: the same for each of the 4 folds | Section 5.2 |
| `external` | external test on the relocated layout, with the models of `joint` | Section 5.3 |
| `report` | confidence intervals, tests, tables and figures | Tables 3, 4, 6–10; Figures 1, 5–7 |

The complete study trains about 300 small networks (7–10 min each on an NVIDIA Titan V). A GPU is
not required. Finished runs are stored and never repeated, so an interrupted execution is resumed
with the same command. The variables can be processed in parallel, as described in the header of
`main.py`.

## Output

Everything is written to `results/`:

| Folder | Content |
|---|---|
| `paper/` | tables (CSV) and figures (PDF) of the paper |
| `summary/` | the same statistics with full precision, and all the pairwise tests |
| `joint/`, `strict/`, `external/` | weights, loss histories, information of the runs and error tables |
| `seeds.json` | random seeds of the networks |
| `masks/`, `protocol.json` | evaluation masks; purge length, duration of the sets and folds |

| File in `paper/` | Paper |
|---|---|
| `table_03_folds.csv` | Table 3 |
| `table_04_hyperparameters.csv` | Table 4 |
| `table_06_joint.csv` | Table 6 |
| `table_07_strict.csv` | Table 7 |
| `table_08_strict_groups.csv` | Table 8 |
| `table_09_external.csv` | Table 9 |
| `table_10_cost.csv` | Table 10 |
| `residual_kriging_gain.csv` | text of Section 5.1 |
| `daily_profiles.pdf` | Figure 1 |
| `gap_length.pdf` | Figure 5 |
| `time_of_day.pdf` | Figure 6 |
| `density.pdf` | Figure 7 |

## Structure

| Module | Content | Paper |
|---|---|---|
| `src/config.py` | every constant of the study | Tables 2 and 5 |
| `src/preprocessing.py` | raw records → curated data | Section 2 |
| `src/protocol.py` | partition, purge, folds, samples, masks and batches | Section 4.2 |
| `src/preparation.py` | data and masks of each experiment | Section 4.2 |
| `src/models.py` | encoders, FC and DeepONet heads, normalization | Sections 3 and 4.1 |
| `src/training.py` | loss, data loaders, schedule and early stopping | Section 4.5 |
| `src/baselines.py` | IDW, kriging, residual interpolators, ridge, temporal references | Section 4.3 |
| `src/evaluation.py` | errors on the stored masks | Section 4.2.4 |
| `src/experiments.py` | the three experiments | Sections 4.2.5–4.2.7 |
| `src/statistics.py` | bootstrap and tests | Section 4.4 |
| `src/summary.py`, `src/report.py` | statistics, tables and figures | Section 5 |
| `src/storage.py` | files of the results and random seeds | – |

## Implementation details

- **Random initializations.** Every network is trained with five random seeds, drawn in the first
  execution and stored in `results/seeds.json`. All the trainings of an execution are used in its
  results. A new results folder draws new seeds, so the errors of the networks change between executions; at sites
  never observed in training (`strict`) the changes can be large, since the outputs of the networks
  are not bounded there. To repeat an execution, copy its `seeds.json` to the new results folder.
- **Deterministic parts.** The masks, the spatial folds, the baselines and the bootstrap use fixed
  seeds.
- **Learning rate.** Its minimum is 1/100 of the initial value: 10⁻⁴ with the FFNN encoder and 10⁻⁵
  with the GCNN encoder.
- **Gap filling.** Missing readings are linearly interpolated in gaps of up to 60 min. Longer gaps,
  due to outages of the whole network (mainly from 2 to 6 March), are filled with references of the
  same device (`preprocessing.fill_gap`). The curated files identify every filled value.
- **Linear interpolation in time.** The reading after the gap is the one that follows the last
  evaluated minute, 4 min before the end of the window (`baselines.LinearTime`).
- **Height-band mean.** This baseline is not listed in the tables of the paper, but it belongs to
  the families of comparisons over which the p-values are adjusted.

## Data

The curated sensor and weather data are available from the corresponding author upon reasonable
request.
