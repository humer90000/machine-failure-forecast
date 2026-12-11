#!/usr/bin/env python
"""Makes a fake (synthetic) table with the same columns as AI4I 2020.

NOT the real dataset. It's here so you can try the whole thing offline or in CI.
The failure rules loosely copy the ones from the dataset description: tool wear,
heat dissipation, power, overstrain and a bit of pure randomness.

  python tools/make_demo_data.py    ->  data/demo_ai4i_like.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "demo_ai4i_like.csv"


def make(n=10000, seed=7):
    rng = np.random.RandomState(seed)
    kind = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])

    air = rng.normal(300.0, 2.0, n)
    process = air + 10.0 + rng.normal(0, 0.75, n)
    torque = np.clip(rng.normal(40, 10, n), 8, 77)
    power0 = rng.normal(6500, 800, n)
    rpm = np.clip(power0 * 9.549 / torque, 1168, 2886)
    wear = rng.randint(0, 254, n)

    power = torque * rpm * 2 * np.pi / 60
    diff = process - air

    twf = ((wear >= 200) & (wear <= 240) & (rng.rand(n) < 0.03)).astype(int)
    hdf = ((diff < 8.6) & (rpm < 1380)).astype(int)
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    limit = np.where(kind == "L", 12000, np.where(kind == "M", 13000, 14000))
    osf = ((wear * torque) > limit).astype(int)
    rnf = (rng.rand(n) < 0.001).astype(int)
    failure = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)

    return pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{k}{47000 + i}" for i, k in enumerate(kind)],
            "Type": kind,
            "Air temperature [K]": air.round(1),
            "Process temperature [K]": process.round(1),
            "Rotational speed [rpm]": rpm.round().astype(int),
            "Torque [Nm]": torque.round(1),
            "Tool wear [min]": wear,
            "Machine failure": failure,
            "TWF": twf,
            "HDF": hdf,
            "PWF": pwf,
            "OSF": osf,
            "RNF": rnf,
        }
    )


if __name__ == "__main__":
    df = make()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows to {OUT}  |  failure rate: {df['Machine failure'].mean() * 100:.2f}%")
    sys.exit(0)
