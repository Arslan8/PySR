"""Optional supervised ordering of binary indexed operator families."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .indexed import _observations


def _features(rows):
    features = []
    for row in rows:
        values = []
        for buffer in row:
            scale = np.max(np.abs(buffer))
            normalized = buffer / (scale or 1.0)
            values.extend(
                (
                    np.log1p(buffer.size),
                    np.log1p(scale),
                    np.mean(normalized),
                    np.mean(normalized**2),
                    np.mean(buffer < 0),
                )
            )
        features.append(values)
    return features


class IndexedSearchGuide:
    """Rank (primitive, reducer) families using examples and positive prior weights."""

    def __init__(self, prior=None):
        self.prior = dict(prior or {})
        if any(not np.isfinite(w) or w <= 0 for w in self.prior.values()):
            raise ValueError("prior weights must be positive and finite")
        self.classifier = None

    def fit(self, tasks, *, random_state=0):
        """Each offline task contains ((primitive, reducer), observation triples)."""
        features, labels, families = [], [], []
        for family, rows in tasks:
            if family not in families:
                families.append(family)
            batch = _features(_observations(rows))
            features.extend(batch)
            labels.extend([families.index(family)] * len(batch))
        model = ExtraTreesClassifier(
            n_estimators=32, random_state=random_state, n_jobs=1
        )
        model.fit(features, labels)
        self.classifier, self.families = model, families
        return self

    def priorities(self, rows):
        probabilities = {}
        if self.classifier is not None:
            probs = self.classifier.predict_proba(_features(rows)).mean(axis=0)
            probabilities = dict(zip(self.families, probs))
        default = 0.01 if probabilities else 1.0
        return {
            f: self.prior.get(f, 1.0) * (default + probabilities.get(f, 0.0))
            for f in probabilities.keys() | self.prior.keys()
        }, default
