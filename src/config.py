"""Shared analysis constants."""

from __future__ import annotations

RANDOM_STATE = 42
TEST_SIZE = 0.20
CLAIM_NB_CAP = 4
EXPOSURE_CAP = 1.0
LARGE_CLAIM_CAP = 100_000.0
TWEEDIE_POWER = 1.5

# Tariff reference cell: modal, interpretable base levels used by the pricing GLM.
TARIFF_BASE = {
    "DrivAgeBand": "41-50",
    "VehAgeBand": "6-10",
    "BonusMalusBand": "50",
    "VehPowerBand": "6",
    "Area": "C",
    "VehBrand": "B12",
    "VehGas": "Regular",
    "Region": "R24",
    "DensityBand": "Q3",
}

DRIV_AGE_BINS = [17, 20, 25, 30, 40, 50, 65, 120]
DRIV_AGE_LABELS = ["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"]

VEH_AGE_BINS = [-0.1, 0, 2, 5, 10, 200]
VEH_AGE_LABELS = ["0", "1-2", "3-5", "6-10", "11+"]

BONUS_BINS = [49, 50, 60, 80, 100, 400]
BONUS_LABELS = ["50", "51-60", "61-80", "81-100", "101+"]

POWER_BINS = [3, 5, 6, 7, 9, 20]
POWER_LABELS = ["4-5", "6", "7", "8-9", "10+"]
