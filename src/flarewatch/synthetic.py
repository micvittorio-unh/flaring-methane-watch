"""Synthetic VNF-like detections: persistent flare sites (some declining under policy),
plus transient biomass fires."""
import numpy as np
import pandas as pd


def make_detections(n_sites=40, days=730, start="2023-01-01", seed=0, center=(31.9, -102.3)):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for s in range(n_sites):
        lat = center[0] + rng.normal(0, 0.4); lon = center[1] + rng.normal(0, 0.5)
        size = rng.lognormal(1.0, 0.8)                     # MW
        p0 = rng.uniform(0.2, 0.8)
        decline = rng.random() < 0.4                       # operator adopts capture
        for i, d in enumerate(dates):
            p = p0 * (1 - 0.8 * i / days if decline else 1)
            if rng.random() < p * 0.7:                     # 0.7 = clear-sky probability
                rows.append((d, lat + rng.normal(0, 0.002), lon + rng.normal(0, 0.002),
                             rng.normal(1800, 120), size * rng.lognormal(0, 0.3), s, decline))
    for _ in range(int(days * 0.8)):                       # biomass/agricultural fires
        rows.append((dates[rng.integers(days)], center[0] + rng.normal(0, 1.2),
                     center[1] + rng.normal(0, 1.2), rng.normal(1150, 120),
                     rng.lognormal(0.5, 1.0), -1, False))
    df = pd.DataFrame(rows, columns=["date", "lat", "lon", "temp_k", "rh_mw", "true_site", "true_decline"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
