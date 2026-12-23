"""
From the raw records of the sensor network to the curated 1-min data set
(Section 2 of the paper).

Steps, applied separately to the *main* and *relocated* measurement windows:

  1. Gateways: temperature and humidity are taken from the external BME680
     sensor, because the internal one is biased by self-heating.
  2. CO2 offsets: the offset of every device with respect to the room is
     estimated from the night readings and subtracted.
  3. Resampling: readings arrive every 57-64 s and are assigned to a regular
     1-min grid, taking for every grid instant the closest reading.
  4. Gap filling: see ``fill_gap`` for the rule applied to each gap length.
  5. Weather: the 10-min records of the MeteoGalicia station are brought to the
     1-min grid and appended to every row.

The output has one row per minute and device. The names of the trace columns
('<variable>_metodo', '<variable>_hueco_min') and their values are in Spanish;
they are kept because they are those of the curated files that are distributed.
"""

import os
import warnings

import numpy as np
import pandas as pd

from src.config import LOCAL_TZ, VARIABLES

TEMP, HUM, CO2 = VARIABLES['T'], VARIABLES['RH'], VARIABLES['CO2']
READINGS = [CO2, TEMP, HUM]
DECIMALS = {CO2: 1, TEMP: 2, HUM: 2}

WINDOWS = ('main', 'relocated')
RAW_FILE = 'hula_wide_raw.csv.gz'
WEATHER_FILE = '{}_meteo_campus_lugo_10m.csv'      # one file per window
CURATED_FILE = 'hula_{}_meteo.csv.gz'              # one file per window

# --- Parameters of the CO2 offsets ---
NIGHT_HOURS = (2, 5)            # local hours in which the room is empty and mixed

# --- Parameters of the gap filling ---
READING_TOLERANCE_S = 45        # maximum distance between a reading and its minute
LINEAR_MAX = 60                 # min: gaps up to this length, linear interpolation
PROFILE_SMOOTH_MAX = 30         # min: holes of the daily profile that are bridged
ANCHOR = 10                     # min of real data used to anchor a reference
WEEK = 7 * 1440                 # min
# Reference used to fill the gaps longer than LINEAR_MAX (network outages).
LONG_GAP_METHOD = {CO2: 'perfil', TEMP: 'semana', HUM: 'combinado'}
# Local holiday (Carnival Tuesday): in the references of the gap filling it is
# treated as a weekend day, since there is no regular occupancy nor heating.
HOLIDAYS = ('2025-03-04',)
ACTIVE_HOURS = (7, 20)          # local hours with possible occupancy or heating


# =============================================================================
# Steps 1-3: cleaning and resampling
# =============================================================================

def load_raw(path):
    """Reads the raw records, sorted by device and time (UTC)."""
    columns = ['ts', 'device', 'node_type', 'period', 'x', 'y', 'z', *READINGS,
               'bme_ext_temp', 'bme_ext_hum']
    df = pd.read_csv(path, usecols=columns)
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    return df.sort_values(['device', 'ts']).reset_index(drop=True)


def use_external_sensor(df):
    """Step 1: T and RH of the gateways (GTW) come from their external sensor."""
    gateway = df['node_type'] == 'GTW'
    df.loc[gateway, TEMP] = df.loc[gateway, 'bme_ext_temp']
    df.loc[gateway, HUM] = df.loc[gateway, 'bme_ext_hum']
    return df


def subtract_co2_offsets(df):
    """
    Step 2: for node i and night d, m_{i,d} is the median reading of the night and
    m_d the median of m_{j,d} over the nodes. The offset of node i is the median
    over the nights of (m_{i,d} - m_d). Offsets are computed separately for each
    measurement window, since the sensors may drift and some were moved.
    """
    local = df['ts'].dt.tz_convert(LOCAL_TZ)
    is_night = (local.dt.hour >= NIGHT_HOURS[0]) & (local.dt.hour < NIGHT_HOURS[1])
    night = df[is_night].assign(date=local[is_night].dt.date)

    level = night.groupby(['period', 'date', 'device'])[CO2].median().rename('level').reset_index()
    room = level.groupby(['period', 'date'])['level'].median().rename('room').reset_index()
    level = level.merge(room, on=['period', 'date'])
    level['difference'] = level['level'] - level['room']
    offset = (level.groupby(['period', 'device'])['difference'].median()
              .rename('offset').reset_index())

    df = df.merge(offset, on=['period', 'device'], how='left')
    df[CO2] = df[CO2] - df['offset'].fillna(0.0)
    return df.drop(columns='offset')


def resample_window(df):
    """
    Step 3: regular 1-min grid of one measurement window. Every grid instant takes
    the closest reading of the device within +-45 s; otherwise it is missing (NaN).
    """
    grid = pd.date_range(df['ts'].min().floor('min'), df['ts'].max().floor('min'), freq='min')
    parts = []
    for device, readings in df.groupby('device'):
        part = pd.merge_asof(pd.DataFrame({'ts': grid}),
                             readings[['ts', *READINGS]].sort_values('ts'),
                             on='ts', direction='nearest',
                             tolerance=pd.Timedelta(seconds=READING_TOLERANCE_S))
        part['device'] = device
        part[['x', 'y', 'z']] = readings[['x', 'y', 'z']].iloc[0].to_numpy()
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out.round(DECIMALS).sort_values(['ts', 'device']).reset_index(drop=True)


# =============================================================================
# Step 4: gap filling
# =============================================================================

def nan_runs(values):
    """List of (start, end) of every run of NaN; `end` is exclusive."""
    is_nan = np.concatenate([[0], np.isnan(values).astype(int), [0]])
    step = np.diff(is_nan)
    return list(zip(np.where(step == 1)[0], np.where(step == -1)[0]))


def bridge_short_holes(values, limit):
    """Linear interpolation of the interior runs of NaN of at most `limit` minutes."""
    out = pd.Series(values).interpolate(limit=limit, limit_area='inside')
    # pandas also fills the first `limit` values of longer runs: undo it
    for start, end in nan_runs(values):
        if end - start > limit:
            out.iloc[start:end] = np.nan
    return out.to_numpy()


def daily_profile(y, day_type, minute_of_day):
    """Reference 1: mean of the device by day type and minute of the day."""
    table = pd.DataFrame({'type': day_type, 'minute': minute_of_day, 'y': y})
    profile = table.groupby(['type', 'minute'])['y'].mean()
    index = pd.MultiIndex.from_arrays([day_type, minute_of_day])
    return bridge_short_holes(profile.reindex(index).to_numpy(), PROFILE_SMOOTH_MAX)


def adjacent_weeks(y, day_type, active):
    """
    Reference 2: mean of the readings of the device 7 days before and 7 days after.
    During the active hours, a week is discarded if its day type differs (e.g. a
    working day whose reference falls on a holiday).
    """
    before, after = np.full(len(y), np.nan), np.full(len(y), np.nan)
    if len(y) > WEEK:
        same_type = day_type[WEEK:] == day_type[:-WEEK]
        before[WEEK:] = np.where(same_type | ~active[WEEK:], y[:-WEEK], np.nan)
        after[:-WEEK] = np.where(same_type | ~active[:-WEEK], y[WEEK:], np.nan)
    with warnings.catch_warnings():               # minutes without any reference
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(np.vstack([before, after]), axis=0)
    return bridge_short_holes(mean, LINEAR_MAX)


def anchor(y, reference, start, end):
    """
    Values of `reference` in the gap [start, end), shifted to match the real data.
    The difference y - reference is averaged over up to ANCHOR valid minutes on each
    side and interpolated linearly along the gap (constant shift if only one side is
    available). Returns None if the reference does not cover the gap or cannot be
    anchored on either side.
    """
    if np.isnan(reference[start:end]).any():
        return None
    shifts = []
    for side in (slice(max(0, start - ANCHOR), start), slice(end, end + ANCHOR)):
        difference = y[side] - reference[side]
        valid = difference[~np.isnan(difference)]
        shifts.append(valid.mean() if len(valid) else np.nan)
    left, right = shifts
    if np.isnan(left) and np.isnan(right):
        return None
    left = right if np.isnan(left) else left
    right = left if np.isnan(right) else right
    weight = np.arange(1, end - start + 1) / (end - start + 1)
    return reference[start:end] + left + (right - left) * weight


def linear(y, start, end):
    """Linear interpolation across the gap; constant at the ends of the series."""
    if start == 0:
        return np.full(end - start, y[end]), 'constante'
    if end == len(y):
        return np.full(end - start, y[start - 1]), 'constante'
    weight = np.arange(1, end - start + 1) / (end - start + 1)
    return y[start - 1] + (y[end] - y[start - 1]) * weight, 'lineal'


def fill_gap(y, start, end, variable, profile, weeks):
    """
    Values and method of one gap [start, end):

      * up to 60 min : linear interpolation in time;
      * longer gaps  : these are outages of the whole network, bridged with an
        anchored reference of the same device:
          CO2 'perfil'    : daily profile;
          T   'semana'    : previous and following weeks;
          RH  'combinado' : mean of both.
        If the reference is not available, the next option is used: the other
        reference and, finally, linear interpolation.
    """
    if end - start <= LINEAR_MAX:
        return linear(y, start, end)
    by_profile = anchor(y, profile, start, end)
    by_weeks = anchor(y, weeks, start, end)
    method = LONG_GAP_METHOD[variable]
    if method == 'combinado' and by_weeks is not None and by_profile is not None:
        return (by_weeks + by_profile) / 2, 'combinado'
    if method != 'perfil' and by_weeks is not None:
        return by_weeks, 'semana'
    if by_profile is not None:
        return by_profile, 'perfil'
    return linear(y, start, end)


def fill_window(df):
    """
    Step 4: fills every gap of one measurement window. Only original readings are
    used as references. Adds two trace columns per variable: the method and the
    length (min) of the gap to which every value belongs (0 = original reading).
    """
    devices = sorted(df['device'].unique())
    grid = pd.DatetimeIndex(sorted(df['ts'].unique()))
    local = grid.tz_convert(LOCAL_TZ)
    holiday = np.isin(local.strftime('%Y-%m-%d'), HOLIDAYS)
    day_type = ((local.day_of_week >= 5) | holiday).astype(int)
    active = np.asarray((local.hour >= ACTIVE_HOURS[0]) & (local.hour < ACTIVE_HOURS[1]))
    minute_of_day = np.asarray(local.hour * 60 + local.minute)

    out = df.set_index(['ts', 'device']).reindex(
        pd.MultiIndex.from_product([grid, devices], names=['ts', 'device'])).reset_index()
    for variable in READINGS:
        original = out[variable].to_numpy(float).reshape(len(grid), len(devices))
        filled = original.copy()
        method = np.full(original.shape, 'original', dtype=object)
        length = np.zeros(original.shape, dtype=int)
        for j in range(len(devices)):
            y = original[:, j]
            profile = daily_profile(y, day_type, minute_of_day)
            weeks = adjacent_weeks(y, day_type, active)
            for start, end in nan_runs(y):
                filled[start:end, j], method[start:end, j] = fill_gap(
                    y, start, end, variable, profile, weeks)
                length[start:end, j] = end - start
        out[variable] = filled.reshape(-1).round(DECIMALS[variable])
        out[f'{variable}_metodo'] = method.reshape(-1)
        out[f'{variable}_hueco_min'] = length.reshape(-1)
    return out


# =============================================================================
# Step 5: weather
# =============================================================================

WEATHER_STEP = pd.Timedelta(minutes=10)
WEATHER_MISSING = -9999
# New column: (column of the station, decimals). All of them are 10-min means.
WEATHER_CONTINUOUS = {'ext_temp': ('TA_AVG_1.5m', 2), 'ext_hr': ('HR_AVG_1.5m', 1),
                      'ext_pres': ('PR_AVG_1.5m', 2), 'ext_rad': ('RS_AVG_1.5m', 1),
                      'ext_viento': ('VV_AVG_10m', 2)}
WIND_DIRECTION, RAIN = 'DV_AVG_10m', 'PP_SUM_1.5m'


def interpolate_angle(x, xp, degrees):
    """Interpolation of an angle (degrees) through its sine and cosine."""
    sine = np.interp(x, xp, np.sin(np.deg2rad(degrees)))
    cosine = np.interp(x, xp, np.cos(np.deg2rad(degrees)))
    return np.rad2deg(np.arctan2(sine, cosine)) % 360


def load_weather(path):
    """
    10-min records of the station on a complete grid. Missing records are linearly
    interpolated and marked in the column 'imputed'.
    """
    columns = [name for name, _ in WEATHER_CONTINUOUS.values()] + [WIND_DIRECTION, RAIN]
    w = pd.read_csv(path, usecols=['observed_at', *columns])
    w.index = pd.to_datetime(w.pop('observed_at'), utc=True)
    w = w.sort_index()[columns].mask(lambda d: d == WEATHER_MISSING)
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq=WEATHER_STEP))
    imputed = w.isna().any(axis=1)

    angle = np.deg2rad(w[WIND_DIRECTION])
    sine = np.sin(angle).interpolate(limit_area='inside')
    cosine = np.cos(angle).interpolate(limit_area='inside')
    w = w.interpolate(limit_area='inside')
    w[WIND_DIRECTION] = np.rad2deg(np.arctan2(sine, cosine)) % 360
    return w.assign(imputed=imputed)


def add_weather(df, weather):
    """
    Appends the weather to every row. A record of the station is the mean (or sum) of
    the 10-min interval that ENDS at its time stamp. Hence, means are assigned to
    the centre of the interval and linearly interpolated to every minute, and the
    accumulated precipitation is assigned to all the minutes of its interval.
    """
    minutes = pd.DatetimeIndex(np.sort(df['ts'].unique()))
    # times in nanoseconds, for the numerical interpolation
    centres = (weather.index - WEATHER_STEP / 2).as_unit('ns').asi8.astype(float)
    x = minutes.as_unit('ns').asi8.astype(float)
    interval = minutes.ceil(WEATHER_STEP)          # time stamp of the interval of each minute

    ext = pd.DataFrame(index=minutes)
    for new, (name, decimals) in WEATHER_CONTINUOUS.items():
        ext[new] = np.interp(x, centres, weather[name].to_numpy()).round(decimals)
    ext['ext_viento_dir'] = interpolate_angle(
        x, centres, weather[WIND_DIRECTION].to_numpy()).round(1) % 360
    ext['ext_lluvia_10min'] = weather[RAIN].reindex(interval).to_numpy().round(2)

    # A minute is imputed if its interval or one of the two neighbouring centres is
    imputed = weather['imputed'].to_numpy()
    k = np.clip(np.searchsorted(centres, x, side='right'), 1, len(centres) - 1)
    ext['ext_imputado'] = (imputed[k - 1] | imputed[k]
                           | weather['imputed'].reindex(interval).to_numpy(bool))
    return pd.concat([df.reset_index(drop=True),
                      ext.reindex(df['ts']).reset_index(drop=True)], axis=1)


# =============================================================================
# Complete preprocessing
# =============================================================================

def curated_paths(data_dir):
    """Paths of the two curated files, the only ones needed by the experiments."""
    return {w: os.path.join(data_dir, CURATED_FILE.format(w)) for w in WINDOWS}


def preprocess(data_dir):
    """Runs steps 1-5 on the raw files of `data_dir` and writes the curated files."""
    df = subtract_co2_offsets(use_external_sensor(load_raw(os.path.join(data_dir, RAW_FILE))))
    for window, path in curated_paths(data_dir).items():
        out = fill_window(resample_window(df[df['period'] == window]))
        out = add_weather(out, load_weather(os.path.join(data_dir, WEATHER_FILE.format(window))))
        out['ts_local'] = out['ts'].dt.tz_convert(LOCAL_TZ).dt.strftime('%Y-%m-%d %H:%M:%S')
        out['ts'] = out['ts'].dt.strftime('%Y-%m-%d %H:%M:%S+00:00')
        trace = [c for v in READINGS for c in (v, f'{v}_metodo', f'{v}_hueco_min')]
        weather = [c for c in out.columns if c.startswith('ext_')]
        out = out[['ts', 'ts_local', 'device', 'x', 'y', 'z', *trace, *weather]]
        out.to_csv(path, index=False)
        filled = (out[f'{CO2}_hueco_min'] > 0).mean()
        print(f'  {window}: {len(out):,} rows, {filled:.1%} of the CO2 values filled -> {path}')
