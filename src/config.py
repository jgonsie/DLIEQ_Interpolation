"""
Configuration of the study: every constant that defines the results is here.

The values are those of the paper (Section 4). Changing any of them changes the
experiment, so none of them can be modified from the command line, except the
reduced settings of ``python main.py --quick``.
"""

from dataclasses import dataclass, field

# =============================================================================
# Variables
# =============================================================================

# Short label (command line, tables and figures) -> column name in the data
# files. The column names come from the firmware of the sensing devices,
# including the misspelling "Compesated".
VARIABLES = {'T': 'TempHeatCompesated',      # air temperature (degrees Celsius)
             'RH': 'HumHeatCompensated',     # relative humidity (%)
             'CO2': 'CO2'}                   # CO2 concentration (ppm)

# Valid measurement range [lower, upper) of every variable. Readings outside
# their range are treated as missing.
VALID_RANGE = {'TempHeatCompesated': (0.0, 65.0),
               'HumHeatCompensated': (0.0, 100.0),
               'CO2': (0.0, 5000.0)}         # the CO2 sensor saturates at 5000 ppm

# Outdoor weather: column in the data files -> short key used in the code.
WEATHER_COLUMNS = {'ext_temp': 'ta',             # air temperature (degrees Celsius)
                   'ext_hr': 'hr',               # relative humidity (%)
                   'ext_pres': 'pr',             # atmospheric pressure (hPa)
                   'ext_rad': 'rs',              # solar radiation (W/m2)
                   'ext_viento': 'vv',           # wind speed (km/h)
                   'ext_viento_dir': 'vdir',     # wind direction (degrees)
                   'ext_lluvia_10min': 'pp'}     # precipitation in 10 min (L/m2)

# Order in which the weather and calendar inputs enter the networks.
WEATHER_KEYS = ('hr', 'pp', 'pr', 'rs', 'ta', 'vdir', 'vv')
TIME_KEYS = ('dayofweek', 'nonworking', 'tod')

LOCAL_TZ = 'Europe/Madrid'        # occupancy and HVAC follow the civil time


# =============================================================================
# Evaluation protocol (Section 4.2)
# =============================================================================

@dataclass(frozen=True)
class ProtocolConfig:
    """Parameters of the temporally blocked evaluation protocol (Table 5)."""

    # --- Week-level partition (Table 2) --------------------------------------
    # Calendar weeks are numbered from the week of Monday 27 January 2025. The
    # record starts on Friday 31 January. Calendar week 9 (24-30 March) has no
    # data, so calendar weeks 10 and 11 are the blocks W9 and W10 of the paper.
    first_monday: str = '2025-01-27'
    week_roles: dict = field(default_factory=lambda: {
        1: 'train',      # W1 : 31 Jan - 2 Feb
        2: 'train',      # W2 : 3 - 9 Feb
        3: 'test',       # W3 : 10 - 16 Feb
        4: 'train',      # W4 : 17 - 23 Feb
        5: 'val',        # W5 : 24 Feb - 2 Mar
        6: 'train',      # W6 : 3 - 9 Mar
        7: 'test',       # W7 : 10 - 16 Mar
        8: 'train',      # W8 : 17 - 23 Mar
        10: 'ext',       # W9 : 2 - 6 Apr   (relocated layout)
        11: 'ext'})      # W10: 7 - 13 Apr  (relocated layout)
    # Any instant between the main and the relocated measurement windows.
    relocation_utc: str = '2025-03-28'

    # --- Purge (Section 4.2.2) -----------------------------------------------
    rho0: float = 0.1                # decorrelation threshold of the ACF
    min_purge_hours: float = 6.0     # lower bound of the purge length b
    max_lag_hours: float = 72.0      # largest lag at which the ACF is computed

    # --- Training samples (Section 4.2.3) ------------------------------------
    subsample_factor: int = 5        # nu: one epoch visits 1/nu of the steps
    n_min: int = 4                   # smallest number of active sensors n_a
    n_max: int = 12                  # largest number of active sensors n_a

    # --- Evaluation masks (Section 4.2.4) ------------------------------------
    window_minutes: int = 30         # Delta t, length of an evaluation window
    eval_stride: int = 5             # one of every 5 minutes is evaluated
    n_masks: int = 10                # R, stored masks per test window and n_a
    gap_windows: tuple = (120, 360, 1440)    # longer windows (min), gap length
    mask_seed: int = 2025            # seed of the stored masks

    # --- Spatial folds (Section 4.2.6) ---------------------------------------
    fold_size: int = 4               # sites per fold
    fold_seed: int = 42              # seed of the z-stratified assignment


PROTOCOL = ProtocolConfig()
FOLDS = (1, 2, 3, 4)                 # numbered as in Table 3
REFERENCE_N_A = 4                    # n_a of all the tables
SLOT_MINUTES = 30                    # resolution of the error over the day


# =============================================================================
# Networks and training (Section 4.5)
# =============================================================================

# '<prediction head>-<sensor encoder>'
ARCHITECTURES = ('FC-FFNN', 'FC-GCNN', 'DeepONet-FFNN', 'DeepONet-GCNN')

LAYERS = {'weather': (5, 3, 2),      # weather encoder
          'time': (3, 2, 1),         # time encoder
          'sensors': (12, 8, 5),     # sensor encoder (FFNN or GCNN)
          'fc': (20, 20),            # hidden layers of the FC head
          'branch': (20, 20),        # hidden layers of the DeepONet branch
          'trunk': (20, 20)}         # hidden layers of the DeepONet trunk
DEEPONET_RANK = 50                   # p, number of basis functions
GCNN_LENGTH_SCALE = 6.0              # l, length scale of the adjacency (m)

N_SEEDS = 5                          # random initializations per network

TRAINING = {
    'batch_size': 64,
    'max_epochs': 700,
    # Initial learning rate of Adam, by sensor encoder.
    'learning_rate': {'FFNN': 1e-2, 'GCNN': 1e-3},
    'lr_factor': 0.5,                # learning-rate reduction factor
    'lr_patience': 40,               # epochs without improvement to reduce it
    'lr_min_ratio': 1e-2,            # minimum rate / initial rate
    'es_patience': 100,              # epochs without improvement to stop
    # The validation loss L improves at epoch e if L_e < (1 - rel_delta) * best.
    # A relative threshold does not depend on the units of the variable.
    'rel_delta': 1e-3}


# =============================================================================
# Baselines (Section 4.3)
# =============================================================================

SPATIAL = ('IDW', 'Kriging', 'ActiveMean', 'HeightBand')
HISTORY = ('Ridge', 'LinearTime', 'Persistence')
RESIDUAL = ('ResidualIDW', 'ResidualKriging')

# Candidate hyperparameters, selected on the validation week.
IDW_POWERS = (1.0, 2.0, 3.0)                                  # q
ANISOTROPY = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)         # kappa
RIDGE_ALPHAS = tuple(10.0 ** k for k in range(-6, 6))         # alpha

VARIOGRAM_STRIDE = 30       # minutes between the steps of the semivariogram
HEIGHT_BANDS = (1.0, 2.0)   # limits (m) of the low, mid and high bands


# =============================================================================
# Statistical inference (Section 4.4)
# =============================================================================

BOOTSTRAP_REPLICATES = 10_000        # B
ALPHA = 0.05                         # significance level; 95% intervals
