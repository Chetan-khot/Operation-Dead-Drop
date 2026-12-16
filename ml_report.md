# Operation DEAD DROP — Machine Learning & Intel Report

## 1. Intel Accuracy Classifier (`data/intel_history.csv`)

We trained binary classifiers on the 600 historical reports (`290` accurate, `310` inaccurate) using 5-fold Stratified Cross-Validation. Features: `age_hrs`, `corroborations`, `signal`, and one-hot encodings of `claim` (`CLEAR`, `FILE`, `MINE`) and `source` (`DRONE`, `INFORMANT`, `SATELLITE`, `SIGINT`).

| Model | 5-Fold CV AUC | Accuracy @ $\tau=0.50$ | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| --- | :---: | :---: | --- |
| **Logistic Regression** (Selected) | **0.8188** | **0.7433** | `[[230, 80], [74, 216]]` |
| **MLP (16, 8)** *(Bonus Comparison)* | 0.8140 | 0.7417 | `[[230, 80], [75, 215]]` |
| Random Forest (`depth=6`) | 0.8033 | 0.7217 | `[[226, 84], [83, 207]]` |
| Gradient Boosting | 0.7692 | 0.7000 | `[[223, 87], [93, 197]]` |

**Key Feature Weights (Standardized LogReg):** `corroborations` (`+0.71`), `source_SATELLITE` (`+0.50`), `signal` (`+0.43`), `source_DRONE` (`+0.27`), vs `source_INFORMANT` (`-0.65`) and `age_hrs` (`-0.63`). Logistic Regression slightly outperforms the non-linear MLP (`0.8188` vs `0.8140` AUC) because the underlying report reliability is well-calibrated and monotonic in age, corroborations, signal, and source credibility, with better out-of-sample generalization on 600 samples.

![ROC Curve and Cost-Based Threshold](roc_curve.png)

---

## 2. Cost-Based Threshold Justification ($\tau^* = 0.87$)

Using the mission cost table (`mine_death = -50`, `file_not_retrieved = -30`, `detour = -1`):
- **False Positive (trusting an inaccurate report)**: Trusting a false `CLEAR` report risks a `-50` mine detonation (expected hazard $\approx 7.5$ across unproven cells), and trusting a false `FILE`/`MINE` report causes multi-step detours ($C_{\text{FP}} \approx 4.0$ overall).
- **False Negative (discarding a valid report)**: Forces the agent to verify safe cells via local sensors at a small detour cost ($C_{\text{FN}} \approx 1.0$).

The Bayes-optimal threshold $\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{4}{4 + 1} = 0.80$ (and $\frac{7.5}{8.5} = 0.88$ for `CLEAR`). Sweeping $\tau \in [0.05, 0.95]$ on CV out-of-fold probabilities minimizes expected cost at **$\tau^* = 0.87$**:
- **CV Confusion Matrix at $\tau^* = 0.87$**: `[[305, 5], [236, 54]]` — False Positives drop by **93.8%** (`80 -> 5`).
- **Live Intel Verification**:
  - `map_A` (`AUC = 1.0000`): `[[5, 0], [6, 3]]` at $\tau^* = 0.87$ (0 False Positives).
  - `map_B` (`AUC = 0.9167`): `[[6, 0], [6, 2]]` at $\tau^* = 0.87$ (0 False Positives). Crucially, at $\tau=0.50$ report `R05` (`CLEAR` at `(4,6)`, $p=0.564$) would be falsely accepted even though `(4,6)` holds a mine; $\tau^* = 0.87$ cleanly rejects it.

---

## 3. Linear Regression & Listening Post Trilateration

Fitting OLS regression on `data/ping_calibration.csv` (`N = 200`):
- **Forward model**: $\text{strength\_dbm} = -28.99 - 6.58 \cdot \text{distance} - 10.71 \cdot \text{foliage}$ ($R^2 = \mathbf{0.9744}$, $\text{RMSE} = 3.08\text{ dBm}$)
- **Inverse distance model**: $\widehat{\text{distance}} = -4.13 - 0.1480 \cdot \text{strength\_dbm} - 1.603 \cdot \text{foliage}$ ($R^2 = \mathbf{0.9742}$, $\text{RMSE} = 0.4624$, $\text{MAE} = 0.3773$)

![Ping Calibration Regression](calibration_plot.png)

Applying the inverse model to the 5 stations in `listening_posts.csv` and minimizing Sum of Squared Errors (SSE) over all 64 grid cells:
- **Map A**: Predicted best cell `(1, 8)` (SSE = `0.3002`) — matches true file `(1, 8)`.
- **Map B**: Predicted best cell `(8, 1)` (SSE = `0.0961`) — matches true file `(8, 1)`.

---

## 4. SIGINT Ping Clustering & Unified Belief Map (Bonus)

- **K-Means ($k=3$) on `sigint_pings.csv`** (42 pings per map):
  - **Map A**: Dominant cluster (`31/42` pings) centered at `(x=7.92, y=1.43)` $\rightarrow$ cell `(1, 8)` (true file `(1, 8)`).
  - **Map B**: Dominant cluster (`31/42` pings) centered at `(x=1.24, y=7.76)` $\rightarrow$ cell `(8, 1)` (true file `(8, 1)`).
- **Belief Map & Revision**: `intel.py` fuses listening-post trilateration, SIGINT cluster density, and ML-scored `FILE` reports into `P(File)`, and combines exact constrained frontier model probabilities with ML-filtered `MINE`/`CLEAR` odds into `P(Mine)`. Whenever sensor percepts prove a cell safe, mined, or file-eliminated, contradicting intel reports are immediately dropped (`Sensors beat intel`).
