"""Paired, cluster-aware uncertainty for held-out experimental contrasts."""
import math
import random


def paired_cluster_interval(rows: list[dict], *, seed: int = 7, draws: int = 2000) -> dict:
    """Rows contain unit_id, cluster_id, treatment and control scalar outcomes.

    Resample whole generalization clusters. Return a descriptive pilot interval;
    this does not correct for multiple contrasts or substitute training repeats.
    """
    if not rows or draws < 100:
        raise ValueError("Need nonempty paired observations and >=100 draws")
    units = set()
    clusters = {}
    for row in rows:
        unit = row["unit_id"]
        if unit in units:
            raise ValueError("Duplicate paired unit")
        units.add(unit)
        difference = float(row["treatment"]) - float(row["control"])
        if not math.isfinite(difference):
            raise ValueError("Nonfinite paired contrast")
        clusters.setdefault(row["cluster_id"], []).append(difference)
    differences = [value for values in clusters.values() for value in values]
    estimate = sum(differences) / len(differences)
    if len(clusters) < 2:
        return {"estimate": estimate, "lower": None, "upper": None,
                "unit_count": len(rows), "cluster_count": len(clusters),
                "status": "insufficient_independent_clusters"}
    rng = random.Random(seed)
    names = sorted(clusters)
    samples = []
    for _ in range(draws):
        values = [x for name in rng.choices(names, k=len(names)) for x in clusters[name]]
        samples.append(sum(values) / len(values))
    samples.sort()
    return {"estimate": estimate, "lower": samples[int(.025 * (draws - 1))],
            "upper": samples[int(.975 * (draws - 1))], "unit_count": len(rows),
            "cluster_count": len(clusters), "resamples": draws,
            "status": "descriptive_cluster_bootstrap"}
