import numpy as np


def mean_confidence_interval(values, confidence=0.95):
    """Normal-approximation CI for independent seed-level measurements."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    mean = float(x.mean())
    if len(x) == 1:
        return {"mean": mean, "lower": mean, "upper": mean, "n": 1}
    # 1.96 is the conventional two-sided 95% normal critical value.
    z = 1.96 if confidence == 0.95 else 1.96
    half = z * float(x.std(ddof=1)) / np.sqrt(len(x))
    return {"mean": mean, "lower": mean-half, "upper": mean+half, "n": int(len(x))}
