"""Synthetic choice-market observations."""

import numpy as np
import torch


def records_for(teacher, seed, n):
    rng = np.random.default_rng(seed)
    records = []
    oracle = []
    for i in range(n):
        # Three products, two measured attributes, and one no-purchase option.
        attributes = rng.normal(size=(3, 2))
        prices = rng.uniform(0.1, 2.5, size=3)
        mass = [2400.0, 1600.0]
        record = {"attributes": attributes.tolist(), "population": mass, "prices": prices.tolist()}
        with torch.no_grad():
            probability = teacher.choice(**record)["demand"].numpy() / sum(mass)
        record["counts"] = rng.multinomial(int(sum(mass)), probability / probability.sum()).tolist()
        records.append(record)
        oracle.append(probability)
    return records, np.array(oracle)
