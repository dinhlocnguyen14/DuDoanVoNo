# Công dụng: Quy đổi Logistic WoE thành thẻ điểm tín dụng.
# Hoạt động: Ghép bin theo Train, học trọng số và tách tổng điểm thành đóng góp từng biến.

"""Train-only WoE Logistic scorecard (R1), with exact additive point accounting."""

import numpy as np
import pandas as pd

from src.features import add_engineered_features
from src.optim_linear import LogisticRegression
from src.woe import WoEBinner, DEFAULT_WOE_FEATURES


def _groups_iv(groups):
    """Compute total smoothed IV of candidate merged groups to break equal-bin-count ties."""
    if len(groups) <= 1:
        return 0.0
    good = np.array([g["good"] for g in groups], dtype=float)
    bad = np.array([g["bad"] for g in groups], dtype=float)
    pg = (good + 0.5) / (good.sum() + 0.5 * len(groups))
    pb = (bad + 0.5) / (bad.sum() + 0.5 * len(groups))
    return float(((pg - pb) * np.log(pg / pb)).sum())


class Scorecard:
    """Score = offset - factor * logit(PD); larger scores mean lower risk.

    Numeric ordered bins are merged using Train counts until WoE is monotone.
    PAY codes are categorical: -2/0 have undocumented semantics, so imposing an
    ordering on the complete code set would be unjustified. Their exception is
    exported explicitly. No Val labels affect binning or model coefficients.
    """

    def __init__(self, *, seed=2033, epochs=1000, learning_rate=0.1, l2=0.001,
                 pdo=20.0, base_score=600.0, base_odds=50.0):
        if not np.isfinite([pdo, base_score, base_odds]).all() or pdo <= 0 or base_odds <= 0:
            raise ValueError("PDO and base odds must be positive and finite.")
        self.seed, self.epochs, self.learning_rate, self.l2 = seed, epochs, learning_rate, l2
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, train, y, *, val=None, y_val=None):
        y = np.asarray(y)
        if y.shape != (len(train),) or set(np.unique(y)) != {0, 1}:
            raise ValueError("Scorecard training requires both 0/1 classes.")
        if (val is None) != (y_val is None):
            raise ValueError("Provide both Val features and labels, or neither.")
        engineered = add_engineered_features(train)
        self.binner_ = WoEBinner(categorical_features=["EDUCATION", "PAY_0", "PAY_2"])
        self.binner_.fit(engineered, y)
        rows, checks = [], []
        for feature in DEFAULT_WOE_FEATURES:
            table = self.binner_.bin_table_.query("feature == @feature")
            original = [dict(keys=[r.bin], good=int(r.good), bad=int(r.bad))
                        for r in table.itertuples()]
            categorical = feature in self.binner_.categorical_features

            def merge(direction):
                groups = [dict(keys=g["keys"].copy(), good=g["good"], bad=g["bad"]) for g in original]
                while len(groups) > 1:
                    ratios = np.array([np.log((g["good"] + .5) / (g["bad"] + .5)) for g in groups])
                    violations = np.flatnonzero(direction * np.diff(ratios) < -1e-12)
                    if not len(violations):
                        break
                    i = int(violations[0])
                    a, b = groups[i:i+2]
                    groups[i:i+2] = [dict(keys=a["keys"] + b["keys"],
                                           good=a["good"] + b["good"], bad=a["bad"] + b["bad"])]
                return groups

            groups = (
                original
                if categorical
                else max([merge(1), merge(-1)], key=lambda cand: (len(cand), _groups_iv(cand)))
            )
            good = np.array([g["good"] for g in groups], dtype=float)
            bad = np.array([g["bad"] for g in groups], dtype=float)
            pg, pb = (good + .5) / (good.sum() + .5 * len(groups)), (bad + .5) / (bad.sum() + .5 * len(groups))
            woe, iv = np.log(pg / pb), (pg - pb) * np.log(pg / pb)
            mapping = {}
            for g, w, part in zip(groups, woe, iv):
                mapping.update({key: float(w) for key in g["keys"]})
                rows.append(dict(feature=feature, bin=" | ".join(g["keys"]), good=g["good"],
                                 bad=g["bad"], total=g["good"]+g["bad"], woe=float(w), iv_part=float(part)))
            self.binner_.woe_maps_[feature] = mapping
            reason = ("Nominal EDUCATION; no numeric ordering." if feature == "EDUCATION" else
                      "PAY -2/0 meanings unverified; retain codes separately, no global ordinal constraint."
                      if categorical else "Adjacent Train bins merged; direction retains most bins; ties broken by IV, then increasing.")
            checks.append(dict(feature=feature, n_bins=len(groups), iv=float(iv.sum()),
                               monotonic_required=not categorical,
                               is_monotonic=bool(np.all(np.diff(woe) >= -1e-12) or np.all(np.diff(woe) <= 1e-12)),
                               policy=reason))
        self.bin_table_ = pd.DataFrame(rows)
        self.bin_checks_ = pd.DataFrame(checks)
        X = self.binner_.transform(engineered).to_numpy()
        self.model_ = LogisticRegression(optimizer="gd", learning_rate=self.learning_rate,
                                        l2=self.l2, max_epochs=self.epochs, seed=self.seed).fit(
                                            X, y, X_val=self.transform(val) if val is not None else None, y_val=y_val)
        if self.model_.status_ not in {"converged", "max_epochs"}:
            raise RuntimeError("Scorecard optimizer failed.")
        self.feature_names_ = list(self.binner_.features)
        self.base_points_ = float(self.offset - self.factor * self.model_.intercept_)
        return self

    def transform(self, frame):
        return self.binner_.transform(add_engineered_features(frame)).to_numpy()

    def predict_proba(self, frame):
        return self.model_.predict_proba(self.transform(frame))

    def score(self, frame):
        X = self.transform(frame)
        return self.offset - self.factor * (X @ self.model_.coef_ + self.model_.intercept_)

    def components(self, frame):
        points = -self.factor * self.transform(frame) * self.model_.coef_
        result = pd.DataFrame(points, columns=self.feature_names_, index=frame.index)
        result.insert(0, "base_points", self.base_points_)
        result["score"] = result.sum(axis=1)
        if not np.allclose(result.score, self.score(frame), rtol=1e-12, atol=1e-10):
            raise AssertionError("Component scores do not match Logistic score.")
        return result

    def points_table(self):
        table = self.bin_table_.copy()
        weights = dict(zip(self.feature_names_, self.model_.coef_))
        table["coefficient"] = table.feature.map(weights)
        table["points"] = -self.factor * table.coefficient * table.woe
        table["base_points"] = self.base_points_
        return table

    def explain(self, frame, top_k=3):
        components = self.components(frame)
        rows = []
        for pos, (_, values) in enumerate(components.iterrows()):
            order = values[self.feature_names_].sort_values().head(top_k)
            for rank, (feature, points) in enumerate(order.items(), 1):
                rows.append(dict(ID=int(frame.iloc[pos].ID), rank=rank, feature=feature,
                                 points=float(points), score=float(values.score),
                                 direction="reduces_score" if points < 0 else "least_protective"))
        return pd.DataFrame(rows)
