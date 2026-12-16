"""
Autonomous Agent for Operation DEAD DROP.

Implements run(sim), uniting:
- Level 1 Propositional KB & Resolution / Frontier Model Checking (prop_kb.py)
- Level 2 First-Order Logic, Unification & Forward/Backward Chaining (fol_kb.py)
- ML Classifier, Clustering, Regression & Belief Map (intel.py)
- Safe BFS Path Planning & Calculated-Risk Decision Engine (planner.py)

Writes a full reasoning & proof trace to trace.log in the project directory.
"""
import os

from fol_kb import Atom, Const, FOLKB, Var
from intel import IntelEngine
from planner import choose_next_action
from prop_kb import PropKB
from sim import MP, SIZE, manhattan, neighbours

TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")


class TraceLogger:
    """Writes structured percept, TELL, ASK, proof, and action entries to trace.log."""

    def __init__(self, path=TRACE_PATH):
        self.path = path
        self.lines = []

    def log(self, text=""):
        self.lines.append(text)

    def flush(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def run(sim, log_path=TRACE_PATH):
    """Main autonomous agent loop called by run_practice.py and the hackathon scorer."""
    percept = sim.reset()

    prop_kb = PropKB()
    fol_kb = FOLKB()
    intel = IntelEngine(sim)
    logger = TraceLogger(log_path)

    logger.log(f"=== OPERATION DEAD DROP TRACE | map={getattr(sim, 'name', 'unknown')} ===")
    logger.log(
        f"ML Priors: {intel.format_belief_summary()} | "
        f"Active Intel Reports={len(intel.active_reports)} (tau_gen={intel.tau_general:.2f}, tau_clr={intel.tau_clear:.2f})"
    )
    for rep in intel.reports:
        logger.log(
            f"  Intel {rep['report_id']}: {rep['claim']} at {rep['cell']} "
            f"[{rep['source']}, age={rep['age_hrs']}h, corr={rep['corroborations']}, sig={rep['signal']}] "
            f"=> P(accurate)={rep['p_accurate']:.3f} (trusted={rep['trusted_at_tau']})"
        )

    step_num = 0
    mine_res_logged = False
    file_res_logged = False

    while not percept["mission_over"]:
        pos = tuple(percept["pos"])
        logger.log("")
        logger.log(
            f"--- Step {step_num} | pos={pos} | tremor={percept['tremor']} | "
            f"signal={percept['signal']} | has_file={percept['has_file']} | "
            f"last_result={percept['last_result']} | actions_left={percept['actions_left']} ---"
        )

        # 1. TELL Propositional KB & run resolution / model checking
        prop_proofs = prop_kb.tell_percept(percept)

        # 2. TELL First-Order KB & run unification + forward chaining
        fol_derived = fol_kb.tell_percept(percept)
        fol_kb.sync_extra_deductions(
            prop_kb.ask_safe(),
            prop_kb.ask_mines(),
            prop_kb.proven_file,
        )

        # 3. Sensors beat intel: revise ML belief map against KB
        dropped = intel.update_beliefs(prop_kb)

        logger.log(
            f"TELL: Visited{pos}, "
            f"{'Tremor' if percept['tremor'] else 'NoTremor'}{pos}, "
            f"Signal={percept['signal']}"
        )
        for dp in dropped:
            logger.log(f"  [INTEL REVISION] {dp}")
        for pp in prop_proofs[:10]:
            logger.log(f"  [PROP PROOF] {pp}")
        if fol_derived:
            shown = [str(a) for a in fol_derived if a.pred in ("Safe", "Mine", "File", "Retrievable")]
            if shown:
                logger.log(f"  [FOL FORWARD CHAINING] Derived: {', '.join(shown[:12])}")

        # Log non-trivial resolution proofs when a mine or the file is pinned down
        if not mine_res_logged and prop_kb.proven_mines:
            mcell = sorted(prop_kb.proven_mines)[0]
            ok_res, res_trace = prop_kb.prove_by_resolution((f"Mine_{mcell[0]}_{mcell[1]}", True))
            if ok_res and res_trace:
                mine_res_logged = True
                logger.log(f"  [RESOLUTION REFUTATION PROOF] Mine at {mcell}:")
                for rt in res_trace[:12]:
                    logger.log(f"  {rt}")
        if not file_res_logged and prop_kb.proven_file is not None:
            fcell = prop_kb.proven_file
            ok_res, res_trace = prop_kb.prove_by_resolution((f"File_{fcell[0]}_{fcell[1]}", True))
            if ok_res and res_trace:
                file_res_logged = True
                logger.log(f"  [RESOLUTION REFUTATION PROOF] File at {fcell}:")
                for rt in res_trace[:12]:
                    logger.log(f"  {rt}")

        # 4. ASK KB for Safe, Mines, File Candidates
        safe_cells = prop_kb.ask_safe()
        mine_cells = prop_kb.ask_mines()
        file_cands = prop_kb.ask_file_candidates()
        logger.log(
            f"ASK: |Safe|={len(safe_cells)}, Mines={sorted(mine_cells)}, "
            f"|FileCands|={len(file_cands)}"
            + (f" ({sorted(file_cands)[:6]})" if len(file_cands) <= 6 else "")
        )

        # 5. Plan action via BFS (or calculated risk if forced)
        action, decision = choose_next_action(
            pos, percept["has_file"], percept["actions_left"], prop_kb, intel
        )

        # 6. FOL Backward Chaining proof for the target cell / Retrievable?
        target = decision.get("target")
        if action[0] == "EXTRACT":
            bc_ok, _, bc_proof = fol_kb.backward_chain(Atom("Retrievable", (Var("x"),)))
            logger.log(f"ASK BC Retrievable(?x) => {bc_ok}")
            for line in bc_proof[:8]:
                logger.log(f"  {line}")
        elif target is not None and not decision.get("risky", False):
            bc_ok, _, bc_proof = fol_kb.backward_chain(Atom("Safe", (Const(target),)))
            logger.log(f"ASK BC Safe({target}) => {bc_ok}")
            for line in bc_proof[:6]:
                logger.log(f"  {line}")
        elif target is not None and decision.get("risky", False):
            logger.log(
                f"ASK RISK JUSTIFICATION: Target {target} unproven; "
                f"P(Mine)={decision.get('p_mine', 0.0):.3f}, P(File)={decision.get('p_file', 0.0):.3f}"
            )

        logger.log(f"ACTION: {action} | {decision['mode']} | {decision['reason']}")

        percept = sim.step(action)
        step_num += 1

    logger.log("")
    logger.log(
        f"=== MISSION ENDED | result={percept['last_result']} | "
        f"alive={percept['agent_alive']} | has_file={percept['has_file']} | "
        f"actions_left={percept['actions_left']} | summary={sim.summary()} ==="
    )
    logger.flush()
    return sim.summary()
