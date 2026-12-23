"""Make Fathom's regression sample, public/samples/greenhouse-yield.csv (M10b).

    python scripts/make_greenhouse_sample.py            # writes public/samples/greenhouse-yield.csv
    python scripts/make_greenhouse_sample.py out.csv    # writes somewhere else

Made-up data, generated here from a fixed seed: no real greenhouse, farm or published dataset was
used or copied. Released under CC0 1.0 (public domain), like this script. The same seed always gives
the same file, byte for byte.

Each row is one growing bed. The yield (kg per square metre) peaks around 25 °C and 70% humidity,
rises with light hours, depends a little on the soil and the planting month, and has multiplicative
(log-normal) noise, so it is mildly right-skewed. No column gives the answer away: the best single
column explains well under half of the yield's spread.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SEED = 20261222
ROWS = 5_000
SOILS = ("loam", "clay", "sandy", "peat")
SOIL_SHARE = (0.4, 0.25, 0.2, 0.15)
# Multiplicative effect of each soil on the yield (log scale).
SOIL_EFFECT = {"loam": 0.10, "clay": -0.05, "sandy": -0.12, "peat": 0.04}
FIRST_DAY = np.datetime64("2023-01-01")
DAYS = 3 * 365
HUMIDITY_MISSING = 0.02
HEADER = "temperature_c,humidity_pct,light_hours,soil_type,planting_date,yield_kg_m2"


def make(seed: int = SEED, rows: int = ROWS) -> list[str]:
    """The CSV lines (header first), without line endings."""
    rng = np.random.default_rng(seed)
    temp = np.clip(rng.normal(24.0, 3.5, rows), 12.0, 36.0).round(1)
    humid = np.clip(rng.normal(66.0, 10.0, rows), 30.0, 95.0).round(1)
    light = rng.uniform(8.0, 18.0, rows).round(1)
    soil = rng.choice(np.array(SOILS), size=rows, p=SOIL_SHARE)
    day = rng.integers(0, DAYS, rows)
    dates = FIRST_DAY + day.astype("timedelta64[D]")
    month = (dates.astype("datetime64[M]").astype(int) % 12) + 1
    noise = rng.normal(0.0, 0.22, rows)
    humid_missing = rng.random(rows) < HUMIDITY_MISSING

    log_yield = (
        1.55
        - 0.006 * (temp - 25.0) ** 2
        - 0.0004 * (humid - 70.0) ** 2
        + 0.055 * (light - 13.0)
        + np.vectorize(SOIL_EFFECT.get)(soil)
        + 0.08 * np.sin(2 * np.pi * (month - 3) / 12)  # spring and early summer plantings do a bit better
        + noise
    )
    yield_kg = np.exp(log_yield).round(2)

    lines = [HEADER]
    for i in range(rows):
        h = "" if humid_missing[i] else f"{humid[i]:.1f}"
        lines.append(f"{temp[i]:.1f},{h},{light[i]:.1f},{soil[i]},{dates[i]},{yield_kg[i]:.2f}")
    return lines


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "public" / "samples" / "greenhouse-yield.csv"
    out.write_bytes(("\n".join(make()) + "\n").encode("utf-8"))
    print(f"wrote {out} ({ROWS:,} rows, seed {SEED})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
