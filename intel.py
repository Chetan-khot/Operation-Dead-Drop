"""
ML Intel, Clustering, Regression, and Belief Map module for Operation DEAD DROP.

Combines:
1. Intel Report Classifier (Logistic Regression loaded from models.json, with
   cost-based threshold tau*) to score reports in intel_live.csv.
2. Sensors-Beat-Intel Revision: drops any report contradicted by sensor-proven
   facts in PropKB.
3. K-Means Clustering on sigint_pings.csv to locate the main transmission hotspot.
4. Linear Regression distance calibration (from ping_calibration.csv) applied to
   listening_posts.csv for least-squares trilateration of the classified file.
5. Unified 8x8 Belief Map (P_file and P_mine) integrating ML priors with exact
   sensor constraints.
"""
import csv
import json
import math
import os
import random

from sim import MP, SIZE

ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
MODELS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_models(sim=None):
    """Load pre-trained model weights from models.json (or train on the fly if missing)."""
    if os.path.exists(MODELS_PATH):
        with open(MODELS_PATH, encoding="utf-8") as f:
            return json.load(f)
    # Fallback: train from sim.data_path if models.json wasn't shipped
    import train_models
    train_models.main()
    with open(MODELS_PATH, encoding="utf-8") as f:
        return json.load(f)


def featurize_report(row, claims, sources):
    age = float(row["age_hrs"])
    corr = float(row["corroborations"])
    sig = float(row["signal"])
    c_vec = [1.0 if row["claim"] == c else 0.0 for c in claims]
    s_vec = [1.0 if row["source"] == s else 0.0 for s in sources]
    return [age, corr, sig] + c_vec + s_vec


def predict_report_prob(row, model_data):
    """Predict P(accurate=1) using exported Logistic Regression parameters."""
    lr = model_data["logreg"]
    x = featurize_report(row, model_data["claims"], model_data["sources"])
    z = lr["intercept"]
    for xi, mi, si, wi in zip(x, lr["scaler_mean"], lr["scaler_scale"], lr["coef"]):
        z += ((xi - mi) / si) * wi
    return _sigmoid(z)


def kmeans_2d(points, k=3, max_iter=50, seed=42):
    """Deterministic pure-Python K-Means for 2D (x, y) coordinates."""
    if not points:
        return [], []
    if len(points) <= k:
        return list(points), list(range(len(points)))

    # k-means++ style deterministic initialization using fixed seed
    rng = random.Random(seed)
    centers = [points[0]]
    # Pick farthest points for reproducible spread
    for _ in range(1, k):
        best_pt = max(
            points,
            key=lambda p: min((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 for c in centers),
        )
        centers.append(best_pt)

    labels = [0] * len(points)
    for _ in range(max_iter):
        changed = False
        for i, p in enumerate(points):
            best_j = min(range(k), key=lambda j: (p[0] - centers[j][0]) ** 2 + (p[1] - centers[j][1]) ** 2)
            if labels[i] != best_j:
                labels[i] = best_j
                changed = True
        new_centers = []
        for j in range(k):
            grp = [points[i] for i in range(len(points)) if labels[i] == j]
            if grp:
                new_centers.append((
                    sum(p[0] for p in grp) / len(grp),
                    sum(p[1] for p in grp) / len(grp),
                ))
            else:
                new_centers.append(centers[rng.randrange(len(points))])
        centers = new_centers
        if not changed:
            break
    return centers, labels


class IntelEngine:
    """Loads map intel, scores reports, clusters pings, and maintains a Bayesian belief map."""

    def __init__(self, sim):
        self.models = load_models(sim)
        self.tau_general = self.models["logreg"]["tau_general"]
        self.tau_clear = self.models["logreg"]["tau_clear"]

        self.reports = self._load_intel_live(sim.map_path("intel_live.csv"))
        self.active_reports = list(self.reports)
        self.dropped_reports = []

        self.cluster_centers, self.cluster_counts, self.primary_cluster = self._analyze_sigint(
            sim.map_path("sigint_pings.csv")
        )
        self.listening_estimates = self._analyze_listening_posts(
            sim.map_path("listening_posts.csv")
        )

        # Static ML spatial priors over the 8x8 grid
        self.file_spatial_prior = self._build_file_spatial_prior()
        self.p_file = dict(self.file_spatial_prior)
        self.p_mine = {c: (0.0 if c in (MP, (1, 2), (2, 1)) else 4.0 / 61.0) for c in ALL_CELLS}

    def _load_intel_live(self, path):
        if not os.path.exists(path):
            return []
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        scored = []
        for r in rows:
            p_acc = predict_report_prob(r, self.models)
            tau = self.tau_clear if r["claim"] == "CLEAR" else self.tau_general
            scored.append({
                "report_id": r["report_id"],
                "cell": (int(r["row"]), int(r["col"])),
                "claim": r["claim"],
                "source": r["source"],
                "age_hrs": float(r["age_hrs"]),
                "corroborations": int(r["corroborations"]),
                "signal": float(r["signal"]),
                "p_accurate": p_acc,
                "trusted_at_tau": p_acc >= tau,
                "status": "ACTIVE",
            })
        return scored

    def _analyze_sigint(self, path):
        if not os.path.exists(path):
            return [], [], (4.5, 4.5)
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pts = [(float(r["x"]), float(r["y"])) for r in rows]
        centers, labels = kmeans_2d(pts, k=3)
        counts = [sum(1 for l in labels if l == j) for j in range(len(centers))]
        top_j = max(range(len(centers)), key=lambda j: counts[j])
        # Note: x is col, y is row
        return centers, counts, centers[top_j]

    def _analyze_listening_posts(self, path):
        if not os.path.exists(path):
            return []
        reg = self.models["regression"]
        b0 = reg["inv_intercept"]
        b_dbm = reg["inv_coef_dbm"]
        b_fol = reg["inv_coef_foliage"]
        estimates = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rr, cc = int(r["row"]), int(r["col"])
                fol = float(r["foliage"])
                dbm = float(r["strength_dbm"])
                d_hat = max(0.0, b0 + b_dbm * dbm + b_fol * fol)
                estimates.append({
                    "post_id": r["post_id"],
                    "cell": (rr, cc),
                    "foliage": fol,
                    "strength_dbm": dbm,
                    "est_dist": d_hat,
                })
        return estimates

    def _build_file_spatial_prior(self):
        """Combine listening-post regression trilateration and SIGINT cluster hotspot."""
        cx, cy = self.primary_cluster  # x=col, y=row
        raw = {}
        sigma_post = 0.65
        sigma_cluster = 1.4
        for r, c in ALL_CELLS:
            # Listening post Gaussian likelihood
            if self.listening_estimates:
                sse = sum(
                    (math.hypot(r - lp["cell"][0], c - lp["cell"][1]) - lp["est_dist"]) ** 2
                    for lp in self.listening_estimates
                )
                l_post = math.exp(-sse / (2.0 * sigma_post * sigma_post))
            else:
                l_post = 1.0
            # SIGINT main cluster Gaussian likelihood
            d2_clust = (c - cx) ** 2 + (r - cy) ** 2
            l_clust = math.exp(-d2_clust / (2.0 * sigma_cluster * sigma_cluster)) + 0.05
            raw[(r, c)] = max(1e-12, l_post * l_clust)
        total = sum(raw.values())
        return {cell: val / total for cell, val in raw.items()}

    def update_beliefs(self, prop_kb):
        """
        Enforce 'Sensors beat intel': drop any report contradicted by proven KB facts,
        then recompute posterior P_file and P_mine belief maps.
        Returns newly dropped report descriptions.
        """
        newly_dropped = []
        kept = []
        for rep in self.active_reports:
            cell = rep["cell"]
            claim = rep["claim"]
            contradicted = False
            reason = ""
            if claim == "MINE" and cell in prop_kb.proven_safe:
                contradicted = True
                reason = f"cell {cell} proven SAFE by sensors"
            elif claim == "CLEAR" and cell in prop_kb.proven_mines:
                contradicted = True
                reason = f"cell {cell} proven MINE by sensors"
            elif claim == "FILE" and (cell in prop_kb.eliminated_file or cell in prop_kb.proven_mines):
                contradicted = True
                reason = f"cell {cell} eliminated as FILE by sensors"

            if contradicted:
                rep["status"] = f"DROPPED ({reason})"
                self.dropped_reports.append(rep)
                newly_dropped.append(
                    f"Intel Revision: Dropped {rep['report_id']} ({claim} at {cell}, "
                    f"p_acc={rep['p_accurate']:.3f}) because {reason}."
                )
            else:
                kept.append(rep)
        self.active_reports = kept

        # Recompute P_file
        if prop_kb.proven_file is not None:
            self.p_file = {c: (1.0 if c == prop_kb.proven_file else 0.0) for c in ALL_CELLS}
        else:
            candidates = prop_kb.ask_file_candidates()
            file_weights = {}
            for c in ALL_CELLS:
                if c not in candidates:
                    file_weights[c] = 0.0
                else:
                    w = self.file_spatial_prior[c]
                    for rep in self.active_reports:
                        if rep["cell"] == c and rep["claim"] == "FILE" and rep["p_accurate"] >= 0.55:
                            p = min(0.95, rep["p_accurate"])
                            w *= p / (1.0 - p)
                    file_weights[c] = w
            tot = sum(file_weights.values())
            if tot > 0:
                self.p_file = {c: v / tot for c, v in file_weights.items()}
            else:
                n_cand = max(1, len(candidates))
                self.p_file = {c: (1.0 / n_cand if c in candidates else 0.0) for c in ALL_CELLS}

        # Recompute P_mine: base prior + surviving ML-filtered intel + sensor truth
        base_odds = (4.0 / 61.0) / (1.0 - 4.0 / 61.0)
        for c in ALL_CELLS:
            if c in prop_kb.proven_safe:
                self.p_mine[c] = 0.0
            elif c in prop_kb.proven_mines:
                self.p_mine[c] = 1.0
            else:
                odds = base_odds
                for rep in self.active_reports:
                    if rep["cell"] != c:
                        continue
                    p = rep["p_accurate"]
                    if rep["claim"] == "MINE" and p >= 0.55:
                        p_eff = min(0.92, p)
                        odds *= p_eff / (1.0 - p_eff)
                    elif rep["claim"] == "CLEAR" and p >= self.tau_clear:
                        p_eff = min(0.92, p)
                        odds *= (1.0 - p_eff) / p_eff
                p_ml_prior = odds / (1.0 + odds)
                if c in prop_kb.exact_mine_probs:
                    # Fuse exact constrained model probability with ML prior
                    p_exact = prop_kb.exact_mine_probs[c]
                    self.p_mine[c] = 0.80 * p_exact + 0.20 * p_ml_prior
                else:
                    self.p_mine[c] = p_ml_prior

        return newly_dropped

    def top_file_cell(self):
        return max(ALL_CELLS, key=lambda c: self.p_file[c])

    def format_belief_summary(self):
        top_files = sorted(
            [(c, self.p_file[c]) for c in ALL_CELLS if self.p_file[c] > 0.01],
            key=lambda kv: -kv[1],
        )[:5]
        cx, cy = self.primary_cluster
        return (
            f"SIGINT hotspot (col={cx:.2f}, row={cy:.2f}) -> near {(round(cy), round(cx))}; "
            f"Top P(File): " + ", ".join(f"{c}:{p:.2f}" for c, p in top_files)
        )
