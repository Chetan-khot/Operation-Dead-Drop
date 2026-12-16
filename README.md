# Operation DEAD DROP — Autonomous Agent

An autonomous logic-and-ML agent for the 8×8 mined-sector simulator (`sim.py`). The agent combines a self-implemented propositional knowledge base, a first-order logic unification and chaining engine, a machine-learning intel fusion pipeline, and safe Breadth-First Search (BFS) planning.

---

## 1. Agent & Environment Description (PEAS & Task Environment)

### PEAS Specification
| Component | Description |
| --- | --- |
| **Performance Measure** | +25 for extracting the classified file at Mission Point `(1,1)`, +8 for staying alive, and up to +7 efficiency bonus (`7 × actions_left / 100`) if extracted. Mistake costs: mine detonation (`-50`), file not retrieved (`-30`), wasted detour (`-1` per step). |
| **Environment** | An 8×8 grid `(row, col)` with `row 1` at the south edge. Contains 3–5 hidden mines and 1 hidden classified file (never co-located). Start cell `(1,1)` (MP) and its two neighbours `(1,2)` and `(2,1)` are always mine-free. Pre-mission CSV intel, SIGINT pings, and listening posts are provided per map. |
| **Actuators** | `("MOVE", "N" \| "E" \| "S" \| "W")` (moves 1 cell; off-grid moves return `BLOCKED` and still consume 1 action) and `("EXTRACT",)` (valid only at `(1,1)` while carrying the file). Budget: 100 actions. |
| **Sensors** | Percept dictionary returned at `reset()` and after each `step()`: `pos`, `tremor` (`True` if a mine is in ≥ 1 of the 4 orthogonal neighbours), `signal` (`"STRONG"` if Manhattan distance to file is 1, `"WEAK"` if 2, `"NONE"` if ≥ 3 or already carried), `last_result`, `agent_alive`, `has_file`, `actions_left`, `mission_over`. |

### Environment Properties
- **Partially Observable**: Mine and file locations are hidden; the agent observes only local `tremor` and `signal` readings at its current cell plus noisy pre-mission intelligence.
- **Deterministic**: Action transitions and sensor readings are deterministic functions of the grid state (no random actuator slippage or random sensor flips during an episode).
- **Sequential**: Every move changes the agent's position, consumes action budget, reveals new constraints, and affects which future paths are proven safe.
- **Static**: Mines and the classified file remain stationary while the agent computes and moves.
- **Discrete**: Discrete 8×8 cell coordinates, discrete action set, discrete sensor categories, and a finite 100-step budget.
- **Single-Agent**: Only the autonomous operative acts in the sector.

---

## 2. Project Architecture

| File | Role |
| --- | --- |
| `sim.py` | Organisers' battlefield simulator (unmodified). |
| `agent.py` | Entry point exposing `run(sim)`. Coordinates KB updates, ML belief revision, BFS planning, and `trace.log` generation. |
| `prop_kb.py` | **Level 1**: Propositional CNF encoding (`Mine_r_c`, `File_r_c`, `Tremor_r_c`, `Strong/Weak/None`), unit propagation, propositional resolution refutation, and exact bounded frontier model checking (including the 3–5 mine bound). |
| `fol_kb.py` | **Level 2**: First-order Horn clauses with variables, unification with occurs check, `forward_chain`, `backward_chain` (e.g. `Safe((r,c))`, `Retrievable(?x)`), and resolution proof extraction. |
| `intel.py` | **ML & Belief Map**: Scores `intel_live.csv` with trained Logistic Regression + cost-based threshold $\tau^*$, runs K-Means on `sigint_pings.csv`, applies Linear Regression trilateration to `listening_posts.csv`, drops sensor-contradicted reports ("Sensors beat intel"), and maintains `P(File)` and `P(Mine)`. |
| `planner.py` | **BFS & Risk Engine**: Shortest-path BFS restricted to proven-safe cells; maximizes expected file elimination + ML guidance; falls back to minimum-`P(Mine)` frontier move only when no proven-safe unvisited cell is reachable. |
| `train_models.py` | Offline training & evaluation script producing `models.json`, `roc_curve.png`, and `calibration_plot.png`. |
| `ml_report.md` | One-page ML evaluation report (CV metrics, ROC/AUC, confusion matrices, cost-based threshold, clustering & regression). |
| `trace.log` | Step-by-step percept, TELL, ASK, forward/backward chaining, resolution proof, and action log from `map_B`. |

---

## 3. Team Roles (Architecture Division)

- **Logic Core Pair (`prop_kb.py`, `fol_kb.py`, `planner.py`)**: Propositional CNF encoding, resolution refutation, bounded frontier model checking, FOL unification, forward/backward chaining, and safe BFS navigation.
- **ML & Intel Pair (`train_models.py`, `intel.py`, `ml_report.md`)**: Classifier training & ROC/cost-threshold analysis, K-Means ping clustering, linear regression calibration & trilateration, and Bayesian belief map fusion.
- **Integration (`agent.py`, `trace.log`, `README.md`)**: Sensor-beats-intel revision loop, calculated-risk fallback, proof logging, and practice/edge testing.

---

## 4. How to Run

```bash
# Run on Practice Map A
python run_practice.py map_A --trace

# Run on Practice Map B (writes trace.log)
python run_practice.py map_B --trace

# (Optional) Re-train ML models and regenerate plots & models.json
python train_models.py
```

`agent.py` loads pre-trained weights from `models.json` in milliseconds with standard Python + `sim.py` (no external SAT/logic libraries, no LLM calls, no hard-coded map data).
