# Operation DEAD DROP — Autonomous Agent

An autonomous logic-and-ML agent for the 8×8 mined-sector simulator (`sim.py`). The agent combines a self-implemented propositional knowledge base, a first-order logic unification and chaining engine, a machine-learning intel fusion pipeline, and safe Breadth-First Search (BFS) planning.

---

## 1. Agent & Environment Description (PEAS & Task Environment)

### PEAS Specification

| Component | Description |
|---|---|
| **Performance Measure** | +25 for extracting the classified file at Mission Point `(1,1)`, +8 for staying alive, and up to +7 efficiency bonus (`7 × actions_left / 100`) if extracted. Mistake costs: mine detonation (`-50`), file not retrieved (`-30`), wasted detour (`-1` per step). |
| **Environment** | An 8×8 grid `(row, col)` with row 1 at the south edge. Contains 3–5 hidden mines and 1 hidden classified file (never co-located). Start cell `(1,1)` (MP) and its two neighbours `(1,2)` and `(2,1)` are always mine-free. |
| **Actuators** | `("MOVE", "N" \| "E" \| "S" \| "W")` and `("EXTRACT",)`. Budget: 100 actions. |
| **Sensors** | Percepts include `pos`, `tremor`, `signal`, `last_result`, `agent_alive`, `has_file`, `actions_left`, and `mission_over`. |

### Environment Properties

- **Partially Observable:** Mine and file locations are hidden.
- **Deterministic:** Action transitions and sensor readings are deterministic.
- **Sequential:** Every move changes position, consumes action budget, and reveals new information.
- **Static:** Mines and the classified file remain stationary.
- **Discrete:** Uses discrete grid coordinates, actions, sensor categories, and a finite action budget.
- **Single-Agent:** Only one autonomous operative acts in the sector.

---

## 2. Project Architecture

| File | Role |
|---|---|
| `sim.py` | Battlefield simulator (unmodified). |
| `agent.py` | Entry point exposing `run(sim)`. Coordinates KB updates, ML belief revision, BFS planning, and trace generation. |
| `prop_kb.py` | Propositional CNF encoding, unit propagation, resolution refutation, and bounded frontier model checking. |
| `fol_kb.py` | First-order Horn clauses, unification with occurs check, forward chaining, backward chaining, and resolution proof extraction. |
| `intel.py` | ML-based intelligence fusion using Logistic Regression, K-Means, Linear Regression, and probability-based belief revision. |
| `planner.py` | Safe BFS planning, expected information gain, ML guidance, and minimum-risk fallback. |
| `train_models.py` | Offline training and evaluation, producing `models.json` and evaluation plots. |
| `ml_report.md` | ML evaluation report covering metrics, ROC/AUC, confusion matrices, and cost-based thresholding. |
| `trace.log` | Step-by-step execution and reasoning log. |

---

## 3. Team Roles (Architecture Division)

- **Logic Core Pair:** Propositional CNF encoding, resolution refutation, bounded frontier model checking, FOL unification, forward/backward chaining, and safe BFS navigation.
- **ML & Intel Pair:** Classifier training, ROC/cost-threshold analysis, K-Means clustering, Linear Regression, and belief-map fusion.
- **Integration:** Sensor-based belief revision, calculated-risk fallback, proof logging, integration, and testing.

---

## 4. How to Run

### Run on Practice Map A

```bash
python run_practice.py map_A --trace
```

### Run on Practice Map B

```bash
python run_practice.py map_B --trace
```

### Retrain ML Models (Optional)

```bash
python train_models.py
```

The agent uses pre-trained weights from `models.json` and standard Python functionality alongside the provided simulator. It does not require external SAT/logic libraries or LLM API calls.

---

## 5. Key Features

- Propositional logic-based mine and file reasoning.
- First-order logic with unification and inference.
- Machine-learning-based intelligence fusion.
- Sensor-driven belief revision.
- Safe BFS-based path planning.
- Risk-aware fallback navigation.
- Execution tracing and ML evaluation.

---

**Project:** Operation DEAD DROP — Autonomous Agent  
**Domain:** Artificial Intelligence, Machine Learning, Logic and Search