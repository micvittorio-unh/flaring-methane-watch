"""Demo: classify VIIRS-Nightfire-like detections, cluster flare sites, estimate
emissions under two destruction-efficiency assumptions, and track policy trends.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from flarewatch import (EmissionFactors, classify_detections, cluster_sites, estimate_emissions,
                        make_detections, routine_flaring_flags, site_catalog, theil_sen_trend)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

raw = make_detections(n_sites=15 if args.quick else 40, days=365 if args.quick else 730, seed=1)
df = classify_detections(raw)
flares = cluster_sites(df[df.source == "flare"])
df = df.merge(flares[["site_id"]], left_index=True, right_index=True, how="left").fillna({"site_id": -1})
cat = site_catalog(flares, n_nights=raw["date"].nunique())
print(f"{len(raw)} detections → {len(cat)} persistent flare sites "
      f"(true: {raw.loc[raw.true_site >= 0, 'true_site'].nunique()})")

reg = estimate_emissions(cat)
field = estimate_emissions(cat, EmissionFactors(destruction_efficiency=0.91))
print(f"Flared volume: {reg.volume_mm3.sum():.1f} million m³")
print(f"CO2e (GWP20) assuming 98% destruction: {reg.co2e20_kt.sum():.1f} kt; "
      f"assuming field-observed 91%: {field.co2e20_kt.sum():.1f} kt "
      f"(+{field.co2e20_kt.sum() / reg.co2e20_kt.sum() - 1:.0%})")

monthly = flares.groupby(pd.Grouper(key="date", freq="MS"))["rh_mw"].sum()
tr = theil_sen_trend(monthly)
print(f"Basin trend in radiant heat: {tr['slope']:+.1f} MW·nights/month (p={tr['p_value']:.3f})")
flags = routine_flaring_flags(df.assign(site_id=df.site_id.astype(int)))
print(f"{len(flags)} sites flagged as routine flaring in the last 90 days")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
o = df[df.source == "other"]
ax[0].scatter(o.lon, o.lat, s=4, c="0.7", label="other fires (T < 1400 K)")
sc = ax[0].scatter(cat.lon, cat.lat, s=10 + 3 * reg.volume_mm3, c=cat.persistence, cmap="inferno_r",
                   edgecolor="k", lw=.3, label="flare sites (size = volume)")
fig.colorbar(sc, ax=ax[0], label="persistence (share of nights)")
for sid in flags.index:
    ax[0].annotate("●", (cat.loc[sid, "lon"], cat.loc[sid, "lat"]), color="red", fontsize=6, ha="center")
ax[0].set_title("Flare site catalogue (red dot = routine flaring flag)"); ax[0].legend(fontsize=8, loc="lower left")
ax[1].plot(monthly.index, monthly.values, marker="o")
ax[1].set_title(f"Monthly radiant heat, Theil–Sen slope {tr['slope']:+.0f}/month"); ax[1].set_ylabel("MW·nights")
fig.tight_layout(); fig.savefig(out / "flaring.png", dpi=120)
print("saved", out / "flaring.png")
