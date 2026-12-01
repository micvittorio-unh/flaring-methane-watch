"""Flared volume, CO2 and methane-slip estimation.

All factors are explicit and overridable — publish the ones you use.
Defaults are order-of-magnitude literature values for screening, *not* for
regulatory reporting:

* ``bcm_per_mw_night`` — volume per unit of nightly radiant heat. Elvidge et al.
  (2016) calibrate VIIRS radiant heat to reported flared volumes; calibrate it
  for your basin with reported data where available.
* Combustion efficiency 0.98 is the regulatory assumption; field studies in the
  Permian found ~0.91 effective destruction once unlit flares are included
  (Plant et al., 2022, *Science* 377).
* GWP: IPCC AR6 fossil methane, GWP100 = 29.8, GWP20 = 82.5.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass
class EmissionFactors:
    bcm_per_mw_night: float = 2.0e-6     # billion m³ gas per MW·night (≈ screening value)
    ch4_mole_fraction: float = 0.80
    destruction_efficiency: float = 0.98
    kg_ch4_per_m3: float = 0.678         # ~15 °C, 1 atm
    t_co2_per_m3_burned: float = 0.0027  # ~2.7 kg CO2 per m³ associated gas burned
    gwp100: float = 29.8
    gwp20: float = 82.5


def estimate_emissions(catalog: pd.DataFrame, factors: EmissionFactors = EmissionFactors()):
    """Add volume (million m³), CO2 (kt), CH4 slip (t) and CO2e (kt, GWP100 & GWP20) per site."""
    f = factors
    c = catalog.copy()
    m3 = c["total_rh_mw_nights"] * f.bcm_per_mw_night * 1e9
    burned = m3 * f.destruction_efficiency
    ch4_t = m3 * f.ch4_mole_fraction * (1 - f.destruction_efficiency) * f.kg_ch4_per_m3 / 1000
    c["volume_mm3"] = m3 / 1e6
    c["co2_kt"] = burned * f.t_co2_per_m3_burned / 1000
    c["ch4_slip_t"] = ch4_t
    c["co2e100_kt"] = c["co2_kt"] + ch4_t * f.gwp100 / 1000
    c["co2e20_kt"] = c["co2_kt"] + ch4_t * f.gwp20 / 1000
    return c
