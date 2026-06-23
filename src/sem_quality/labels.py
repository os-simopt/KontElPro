"""Default expert quality labels from the original SEM quality notebook.

The values represent expert-assigned quality scores in the range [0, 1].
For public experiments, prefer loading labels from a CSV file and keep this
mapping only for reproducing the original notebook setup.
"""

from __future__ import annotations

import math

DEFAULT_LABELS: dict[str, float] = {
    "001": 0.1,
    "002": 0.1,
    "003": 0.1,
    "004": 0.1,
    "005": 0.9,
    "006": 0.5,
    "007": 0.5,
    "008": 0.1,
    "009": 0.8,
    "010": 1.0,
    "011": 0.8,
    "012": 1.0,
    "013": 0.8,
    "014": 0.9,
    "015": 0.8,
    "016": 0.7,
    "017": 1.0,
    "018": math.nan,
    "019": math.nan,
    "020": 0.5,
    "021": 0.6,
    "022": 0.5,
    "023": 0.5,
    "024": 0.4,
    "025": 0.3,
    "026": 0.5,
    "027": 0.2,
    "028": 0.4,
    "029": 0.5,
    "030": 0.6,
    "031": 1.0,
    "032": 0.9,
    "033": 0.6,
    "034": 0.7,
    "035": 0.9,
    "036": 1.0,
    "037": 0.9,
    "038": 1.0,
    "039": 0.9,
    "040": 1.0,
    "041": 0.5,
    "042": 0.7,
}
