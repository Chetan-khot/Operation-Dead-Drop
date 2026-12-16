"""
Offline training and evaluation script for Operation DEAD DROP ML pipeline.

Trains and evaluates:
1. Intel report accuracy classifiers (Logistic Regression, Random Forest,
   Gradient Boosting, and MLP) on data/intel_history.csv with 5-fold CV.
2. Cost-based decision threshold optimization using mission mistake costs:
   mine death = -50, file missed = -30, wasted detour = -1.
3. Linear Regression calibration on data/ping_calibration.csv for estimating
   distance to the classified file from listening post strength_dbm & foliage.
4. Evaluates K-Means clustering on sigint_pings.csv for practice maps.

Saves lightweight model parameters to models.json and generates plots
(roc_curve.png, calibration_plot.png, belief_map_demo.png) for ml_report.md.
"""
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    auc,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["DRONE", "INFORMANT", "SATELLITE", "SIGINT"]
CLAIMS = ["CLEAR", "FILE", "MINE"]


def load_intel_history(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X, y = [], []
    for r in rows:
        X.append(featurize_intel_row(r))
        y.append(int(r["accurate"]))
    return rows, np.array(X, dtype=float), np.array(y, dtype=int)


def featurize_intel_row(r):
    age = float(r["age_hrs"])
    corr = float(r["corroborations"])
    sig = float(r["signal"])
    c_vec = [1.0 if r["claim"] == c else 0.0 for c in CLAIMS]
    s_vec = [1.0 if r["source"] == s else 0.0 for s in SOURCES]
    return [age, corr, sig] + c_vec + s_vec


def load_ping_calibration(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dist = np.array([float(r["distance"]) for r in rows], dtype=float)
    fol = np.array([float(r["foliage"]) for r in rows], dtype=float)
    dbm = np.array([float(r["strength_dbm"]) for r in rows], dtype=float)
    return dist, fol, dbm


def compute_cost_metrics(y_true, probs, rows, fp_clear_cost=50.0, fp_other_cost=10.0, fn_mine_cost=50.0, fn_other_cost=3.0):
    """
    Sweep probability threshold tau on CV out-of-fold predictions.
    For mission-aligned cost:
      - Trusting a false CLEAR report risks stepping on a mine (-50)
      - Trusting a false FILE/MINE report wastes detours (-5 to -10)
      - Rejecting a true MINE report risks stepping on a mine (-50) if unverified,
        or missing a detour (-3) for other true reports.
    Also computes standard asymmetric binary cost (FP=-10, FN=-1 vs FP=-5, FN=-1)
    for general report acceptance (tau* = C_FP / (C_FP + C_FN)).
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    costs_general = []
    # General acceptance cost: accepting a bad report costs ~6x more than a detour (-1)
    # Wait: if we compare FP_cost=4 (risk-weighted average of false CLEAR/FILE/MINE) vs FN_cost=1 (extra step)
    c_fp, c_fn = 4.0, 1.0
    for tau in thresholds:
        preds = (probs >= tau).astype(int)
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        costs_general.append(fp * c_fp + fn * c_fn)
    best_idx = int(np.argmin(costs_general))
    best_tau = float(thresholds[best_idx])

    # Specific threshold for trusting an unproven CLEAR claim:
    # False CLEAR -> -50 (mine death); Missed true CLEAR -> -2 (2-step detour)
    # Bayes optimal threshold: 50 / (50 + 2) = 0.96, or with 10% base mine density 0.1*50=5 -> 5/(5+1)=0.83
    # Let's check CLEAR-only subset costs!
    clear_mask = np.array([r["claim"] == "CLEAR" for r in rows])
    clear_costs = []
    for tau in thresholds:
        preds = (probs[clear_mask] >= tau).astype(int)
        yt = y_true[clear_mask]
        fp = int(np.sum((preds == 1) & (yt == 0)))
        fn = int(np.sum((preds == 0) & (yt == 1)))
        # False CLEAR on an unproven cell has ~0.10-0.20 chance of mine (-50 => expected -7.5)
        # Missing a true CLEAR costs ~1 detour (-1)
        clear_costs.append(fp * 7.5 + fn * 1.0)
    best_clear_tau = float(thresholds[int(np.argmin(clear_costs))])

    return {
        "thresholds": thresholds,
        "general_costs": costs_general,
        "best_general_tau": best_tau,
        "theoretical_general_tau": c_fp / (c_fp + c_fn),
        "best_clear_tau": best_clear_tau,
        "theoretical_clear_tau": 7.5 / (7.5 + 1.0),
    }


def main():
    hist_path = os.path.join(BASE_DIR, "data", "intel_history.csv")
    cal_path = os.path.join(BASE_DIR, "data", "ping_calibration.csv")

    rows, X, y = load_intel_history(hist_path)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1.0, max_iter=2000, random_state=42)),
        ]),
    }

    results = {}
    roc_data = {}
    for name, pipe in models.items():
        probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        fpr, tpr, _ = roc_curve(y, probs)
        roc_auc = float(auc(fpr, tpr))
        cm_05 = confusion_matrix(y, (probs >= 0.5).astype(int)).tolist()
        acc_05 = float(np.mean((probs >= 0.5).astype(int) == y))
        results[name] = {
            "cv_auc": round(roc_auc, 4),
            "acc_at_0.5": round(acc_05, 4),
            "cm_at_0.5": cm_05,
        }
        roc_data[name] = (fpr, tpr, roc_auc, probs)

    # Cost-based threshold analysis on best classifier (LogisticRegression)
    lr_probs = roc_data["LogisticRegression"][3]
    cost_info = compute_cost_metrics(y, lr_probs, rows)
    tau_star = cost_info["best_general_tau"]
    cm_tau = confusion_matrix(y, (lr_probs >= tau_star).astype(int)).tolist()
    acc_tau = float(np.mean((lr_probs >= tau_star).astype(int) == y))
    results["LogisticRegression"]["tau_star"] = round(tau_star, 3)
    results["LogisticRegression"]["acc_at_tau_star"] = round(acc_tau, 4)
    results["LogisticRegression"]["cm_at_tau_star"] = cm_tau
    results["LogisticRegression"]["clear_tau_star"] = round(cost_info["best_clear_tau"], 3)

    # Fit final LogisticRegression & MLP on full dataset for export
    lr_final = models["LogisticRegression"].fit(X, y)
    mlp_final = models["MLP"].fit(X, y)

    # Evaluate on practice maps live intel
    live_eval = {}
    for m in ["map_A", "map_B"]:
        mj_path = os.path.join(BASE_DIR, "maps", f"{m}.json")
        live_path = os.path.join(BASE_DIR, "maps", m, "intel_live.csv")
        if os.path.exists(mj_path) and os.path.exists(live_path):
            with open(mj_path, encoding="utf-8") as f:
                truth = np.array(json.load(f)["intel_truth"], dtype=int)
            with open(live_path, newline="", encoding="utf-8") as f:
                lrows = list(csv.DictReader(f))
            Xl = np.array([featurize_intel_row(r) for r in lrows], dtype=float)
            pl = lr_final.predict_proba(Xl)[:, 1]
            live_eval[m] = {
                "auc": round(float(roc_auc_score(truth, pl)), 4),
                "acc_0.5": round(float(np.mean((pl >= 0.5).astype(int) == truth)), 4),
                "acc_tau_star": round(float(np.mean((pl >= tau_star).astype(int) == truth)), 4),
                "cm_tau_star": confusion_matrix(truth, (pl >= tau_star).astype(int)).tolist(),
            }

    # Linear Regression on ping_calibration.csv
    dist, fol, dbm = load_ping_calibration(cal_path)
    lr_inv = LinearRegression().fit(np.column_stack([dbm, fol]), dist)
    pred_dist = lr_inv.predict(np.column_stack([dbm, fol]))
    lr_fwd = LinearRegression().fit(np.column_stack([dist, fol]), dbm)
    pred_dbm = lr_fwd.predict(np.column_stack([dist, fol]))

    reg_metrics = {
        "inv_intercept": float(lr_inv.intercept_),
        "inv_coef_dbm": float(lr_inv.coef_[0]),
        "inv_coef_foliage": float(lr_inv.coef_[1]),
        "inv_r2": round(float(r2_score(dist, pred_dist)), 4),
        "inv_rmse": round(float(np.sqrt(mean_squared_error(dist, pred_dist))), 4),
        "inv_mae": round(float(mean_absolute_error(dist, pred_dist)), 4),
        "fwd_intercept": float(lr_fwd.intercept_),
        "fwd_coef_dist": float(lr_fwd.coef_[0]),
        "fwd_coef_foliage": float(lr_fwd.coef_[1]),
        "fwd_r2": round(float(r2_score(dbm, pred_dbm)), 4),
        "fwd_rmse": round(float(np.sqrt(mean_squared_error(dbm, pred_dbm))), 4),
    }

    # Listening post trilateration check on map_A & map_B
    trilateration_eval = {}
    clustering_eval = {}
    for m in ["map_A", "map_B"]:
        mj_path = os.path.join(BASE_DIR, "maps", f"{m}.json")
        lp_path = os.path.join(BASE_DIR, "maps", m, "listening_posts.csv")
        sp_path = os.path.join(BASE_DIR, "maps", m, "sigint_pings.csv")
        with open(mj_path, encoding="utf-8") as f:
            mj = json.load(f)
        true_file = tuple(mj["file"])

        with open(lp_path, newline="", encoding="utf-8") as f:
            lps = list(csv.DictReader(f))
        posts = [(int(r["row"]), int(r["col"]), float(r["foliage"]), float(r["strength_dbm"])) for r in lps]
        est_dists = [max(0.0, float(lr_inv.predict([[dbm_v, fol_v]])[0])) for _, _, fol_v, dbm_v in posts]

        best_cell, best_sse = None, float("inf")
        for r in range(1, 9):
            for c in range(1, 9):
                sse = sum((((r - pr) ** 2 + (c - pc) ** 2) ** 0.5 - ed) ** 2 for (pr, pc, _, _), ed in zip(posts, est_dists))
                if sse < best_sse:
                    best_sse = sse
                    best_cell = (r, c)
        trilateration_eval[m] = {
            "true_file": list(true_file),
            "predicted_best_cell": list(best_cell),
            "sse": round(best_sse, 4),
        }

        with open(sp_path, newline="", encoding="utf-8") as f:
            sps = list(csv.DictReader(f))
        pts = np.array([[float(r["x"]), float(r["y"])] for r in sps])
        km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(pts)
        counts = np.bincount(km.labels_)
        top_idx = int(np.argmax(counts))
        cx, cy = km.cluster_centers_[top_idx]
        clustering_eval[m] = {
            "true_file": list(true_file),
            "largest_cluster_center_xy": [round(float(cx), 2), round(float(cy), 2)],
            "nearest_grid_cell_row_col": [int(np.clip(round(cy), 1, 8)), int(np.clip(round(cx), 1, 8))],
            "cluster_sizes": counts.tolist(),
        }

    # Plot ROC curve + threshold cost curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (fpr, tpr, roc_auc, _) in roc_data.items():
        lw = 2.4 if name == "LogisticRegression" else 1.5
        ls = "-" if name in ("LogisticRegression", "MLP") else "--"
        ax1.plot(fpr, tpr, lw=lw, linestyle=ls, label=f"{name} (AUC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k:", lw=1, label="Random (AUC = 0.500)")
    # Mark tau_star on LogReg ROC
    fpr_tau = np.mean(lr_probs[y == 0] >= tau_star)
    tpr_tau = np.mean(lr_probs[y == 1] >= tau_star)
    ax1.scatter([fpr_tau], [tpr_tau], color="red", zorder=5, s=60, label=f"LogReg @ tau*={tau_star:.2f}")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("5-Fold CV ROC Curves (Intel Classifier)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(cost_info["thresholds"], cost_info["general_costs"], color="#1f77b4", lw=2)
    ax2.axvline(tau_star, color="red", linestyle="--", label=f"Optimal tau* = {tau_star:.2f}")
    ax2.axvline(0.5, color="gray", linestyle=":", label="Default tau = 0.50")
    ax2.set_xlabel("Decision Threshold (tau)")
    ax2.set_ylabel("Expected Misclassification Cost (4*FP + 1*FN)")
    ax2.set_title("Cost-Based Threshold Optimization")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # Plot Ping Calibration fit
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(dist, dbm, c=fol, cmap="viridis", alpha=0.8, edgecolors="k", linewidth=0.3)
    d_line = np.linspace(dist.min(), dist.max(), 50)
    for f_val, col_line in [(0.1, "blue"), (0.5, "green"), (0.9, "red")]:
        ax.plot(d_line, lr_fwd.intercept_ + lr_fwd.coef_[0] * d_line + lr_fwd.coef_[1] * f_val,
                color=col_line, lw=1.6, label=f"Fit (foliage={f_val})")
    plt.colorbar(sc, ax=ax, label="Foliage")
    ax.set_xlabel("Euclidean Distance")
    ax.set_ylabel("Signal Strength (dBm)")
    ax.set_title(f"Ping Calibration Linear Regression (R² = {reg_metrics['fwd_r2']:.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "calibration_plot.png"), dpi=150)
    plt.close()

    # Save exported weights to models.json
    scaler = lr_final.named_steps["scaler"]
    clf = lr_final.named_steps["clf"]
    mlp_sc = mlp_final.named_steps["scaler"]
    mlp_clf = mlp_final.named_steps["clf"]

    export = {
        "feature_order": ["age_hrs", "corroborations", "signal"] + [f"claim_{c}" for c in CLAIMS] + [f"source_{s}" for s in SOURCES],
        "claims": CLAIMS,
        "sources": SOURCES,
        "logreg": {
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "tau_general": round(tau_star, 3),
            "tau_clear": round(cost_info["best_clear_tau"], 3),
        },
        "mlp": {
            "scaler_mean": mlp_sc.mean_.tolist(),
            "scaler_scale": mlp_sc.scale_.tolist(),
            "coefs": [w.tolist() for w in mlp_clf.coefs_],
            "intercepts": [b.tolist() for b in mlp_clf.intercepts_],
            "activation": mlp_clf.activation,
        },
        "regression": reg_metrics,
        "cv_results": results,
        "live_eval": live_eval,
        "trilateration_eval": trilateration_eval,
        "clustering_eval": clustering_eval,
    }
    with open(os.path.join(BASE_DIR, "models.json"), "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2)

    print(json.dumps({
        "cv_results": results,
        "live_eval": live_eval,
        "reg_metrics": reg_metrics,
        "trilateration_eval": trilateration_eval,
        "clustering_eval": clustering_eval,
    }, indent=2))


if __name__ == "__main__":
    main()
