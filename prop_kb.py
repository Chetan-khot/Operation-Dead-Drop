"""
Level 1: Propositional Logic & Knowledge Base for Operation DEAD DROP.

Implements:
- Propositional symbol encoding for an 8x8 grid:
    Mine_r_c, File_r_c, Tremor_r_c, Strong_r_c, Weak_r_c, None_r_c
- Domain rules in Conjunctive Normal Form (CNF):
    - MP (1,1) and its neighbours (1,2), (2,1) are mine-free (~Mine)
    - No cell holds both a mine and the file (~Mine_r_c | ~File_r_c)
    - Exactly one cell holds the file (at-least-one + pairwise at-most-one)
    - Percept biconditionals & implications (Tremor, Strong, Weak, None)
- Own inference engine (no external SAT/logic libraries):
    - Unit propagation
    - Propositional resolution refutation with explicit proof trace
    - Exact bounded frontier model checking (including 3..5 total mines constraint)
"""
from collections import deque
from sim import MP, SIZE, manhattan, neighbours

ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
MIN_MINES = 3
MAX_MINES = 5


def sym(prefix, cell):
    return f"{prefix}_{cell[0]}_{cell[1]}"


def pos_lit(symbol):
    return (symbol, True)


def neg_lit(symbol):
    return (symbol, False)


def negate_lit(lit):
    return (lit[0], not lit[1])


def fmt_lit(lit):
    return lit[0] if lit[1] else f"~{lit[0]}"


def fmt_clause(clause):
    if not clause:
        return "FALSE (Empty Clause)"
    return "(" + " | ".join(sorted(fmt_lit(l) for l in clause)) + ")"


class PropKB:
    """Propositional logic knowledge base with resolution refutation & frontier model checking."""

    def __init__(self):
        # CNF clauses: list of frozenset[(symbol, bool)]
        self.clauses = []
        self.active_clauses = []
        self.clause_set = set()
        self.unit_values = {}  # symbol -> bool

        # Cached domain state deduced by unit propagation / resolution / model checking
        self.proven_safe = set()
        self.proven_mines = set()
        self.eliminated_file = set()
        self.proven_file = None

        # Active constraints for fast local model checking & resolution
        # List of (source_cell, set_of_neighbour_cells) for Tremor=True
        self.tremor_disjunctions = []
        self.visited_cells = set()
        self.percept_history = []
        self.last_proofs = []

        # Exact conditional mine probabilities from bounded model counting (populated on update)
        self.exact_mine_probs = {}

        self._init_domain_axioms()

    def add_clause(self, lits, tag=None):
        """Add a CNF clause (iterable of (symbol, bool)); drop tautologies."""
        clause = frozenset(lits)
        # Check tautology (both P and ~P present)
        syms = {}
        for s, val in clause:
            if s in syms and syms[s] != val:
                return False
            syms[s] = val
        if clause not in self.clause_set:
            self.clause_set.add(clause)
            self.clauses.append(clause)
            if len(clause) == 1:
                s, val = next(iter(clause))
                self.unit_values[s] = val
            else:
                self.active_clauses.append(clause)
            return True
        return False

    def _init_domain_axioms(self):
        # MP and its two neighbours are always clear of mines
        for cell in [MP, (1, 2), (2, 1)]:
            self.add_clause([neg_lit(sym("Mine", cell))])
            self.proven_safe.add(cell)

        # No cell holds both a mine and the file
        for cell in ALL_CELLS:
            self.add_clause([neg_lit(sym("Mine", cell)), neg_lit(sym("File", cell))])

        # At least one cell holds the file
        self.add_clause([pos_lit(sym("File", c)) for c in ALL_CELLS])

        # At most one cell holds the file (pairwise mutex)
        for i in range(len(ALL_CELLS)):
            fi = neg_lit(sym("File", ALL_CELLS[i]))
            for j in range(i + 1, len(ALL_CELLS)):
                self.add_clause([fi, neg_lit(sym("File", ALL_CELLS[j]))])

    def tell_percept(self, percept):
        """
        Update the KB with a simulator percept dictionary.
        Returns a list of newly deduced proof summaries (strings).
        """
        pos = tuple(percept["pos"])
        tremor = bool(percept["tremor"])
        signal = percept["signal"]
        has_file = bool(percept["has_file"])
        last_result = percept.get("last_result", "")

        self.visited_cells.add(pos)
        self.percept_history.append((pos, tremor, signal, has_file, last_result))
        self.last_proofs = []

        # Stepping onto pos safely proves ~Mine_pos
        if percept.get("agent_alive", True):
            self.add_clause([neg_lit(sym("Mine", pos))])

        # File status at pos / signal rules (only valid before or at pickup)
        if last_result == "FOUND_FILE":
            self.add_clause([pos_lit(sym("File", pos))])
            self.proven_file = pos
            self.last_proofs.append(
                f"Unit Fact: FOUND_FILE at {pos} => File_{pos[0]}_{pos[1]} is TRUE; "
                f"all other File_r_c eliminated by uniqueness."
            )
        elif not has_file:
            self.add_clause([neg_lit(sym("File", pos))])

        # Tremor biconditional instantiation for pos:
        # Tremor_pos <=> (Mine_n1 | Mine_n2 | ...)
        nbrs = neighbours(pos)
        t_sym = sym("Tremor", pos)
        # (-T | M1 | M2 | ...)
        self.add_clause([neg_lit(t_sym)] + [pos_lit(sym("Mine", n)) for n in nbrs])
        # (T | -Mn) for each neighbour
        for n in nbrs:
            self.add_clause([pos_lit(t_sym), neg_lit(sym("Mine", n))])

        if tremor:
            self.add_clause([pos_lit(t_sym)])
            self.add_clause([pos_lit(sym("Mine", n)) for n in nbrs])
            self.tremor_disjunctions.append((pos, set(nbrs)))
        else:
            self.add_clause([neg_lit(t_sym)])
            for n in nbrs:
                if self.add_clause([neg_lit(sym("Mine", n))]):
                    self.last_proofs.append(
                        f"Resolution: ~{t_sym} & ({t_sym} | ~Mine_{n[0]}_{n[1]}) "
                        f"|- ~Mine_{n[0]}_{n[1]} (Safe {n})"
                    )

        # Signal rules only apply while the file has NOT been picked up yet
        if not has_file and last_result != "FOUND_FILE":
            if signal == "STRONG":
                s_sym = sym("Strong", pos)
                self.add_clause([pos_lit(s_sym)])
                d1 = [c for c in ALL_CELLS if manhattan(pos, c) == 1]
                self.add_clause([neg_lit(s_sym)] + [pos_lit(sym("File", c)) for c in d1])
                self.add_clause([pos_lit(sym("File", c)) for c in d1])
                for c in ALL_CELLS:
                    if manhattan(pos, c) != 1:
                        self.add_clause([neg_lit(s_sym), neg_lit(sym("File", c))])
                        self.add_clause([neg_lit(sym("File", c))])
            elif signal == "WEAK":
                w_sym = sym("Weak", pos)
                self.add_clause([pos_lit(w_sym)])
                d2 = [c for c in ALL_CELLS if manhattan(pos, c) == 2]
                self.add_clause([neg_lit(w_sym)] + [pos_lit(sym("File", c)) for c in d2])
                self.add_clause([pos_lit(sym("File", c)) for c in d2])
                for c in ALL_CELLS:
                    if manhattan(pos, c) != 2:
                        self.add_clause([neg_lit(w_sym), neg_lit(sym("File", c))])
                        self.add_clause([neg_lit(sym("File", c))])
            elif signal == "NONE":
                n_sym = sym("None", pos)
                self.add_clause([pos_lit(n_sym)])
                for c in ALL_CELLS:
                    if manhattan(pos, c) <= 2:
                        self.add_clause([neg_lit(n_sym), neg_lit(sym("File", c))])
                        self.add_clause([neg_lit(sym("File", c))])

        # Run unit propagation + resolution + frontier model checking
        self._propagate_and_infer()
        return list(self.last_proofs)

    def _propagate_and_infer(self):
        """Fixed-point unit propagation + propositional resolution + bounded model checking."""
        changed = True
        while changed:
            changed = False
            still_active = []
            for clause in self.active_clauses:
                unresolved = []
                satisfied = False
                for lit in clause:
                    s, val = lit
                    if s in self.unit_values:
                        if self.unit_values[s] == val:
                            satisfied = True
                            break
                    else:
                        unresolved.append(lit)
                if satisfied:
                    continue
                if len(unresolved) == 1:
                    lit = unresolved[0]
                    s, val = lit
                    if s not in self.unit_values:
                        self.unit_values[s] = val
                        self.add_clause([lit])
                        changed = True
                        if s.startswith("Mine_"):
                            r, c = map(int, s.split("_")[1:])
                            cell = (r, c)
                            if val:
                                self.last_proofs.append(
                                    f"Unit Resolution: {fmt_clause(clause)} |- {s} (Mine at {cell})"
                                )
                            else:
                                self.last_proofs.append(
                                    f"Unit Resolution: {fmt_clause(clause)} |- ~{s} (Safe {cell})"
                                )
                        elif s.startswith("File_") and val:
                            r, c = map(int, s.split("_")[1:])
                            self.last_proofs.append(
                                f"Unit Resolution: {fmt_clause(clause)} |- {s} (File at {(r, c)})"
                            )
                else:
                    still_active.append(clause)
            self.active_clauses = still_active

        # Sync sets from unit_values
        for cell in ALL_CELLS:
            ms = sym("Mine", cell)
            fs = sym("File", cell)
            if self.unit_values.get(ms) is False:
                self.proven_safe.add(cell)
            elif self.unit_values.get(ms) is True:
                self.proven_mines.add(cell)
                self.eliminated_file.add(cell)
                if self.unit_values.get(fs) is None:
                    self.add_clause([neg_lit(fs)])
                    self.unit_values[fs] = False

            if self.unit_values.get(fs) is False:
                self.eliminated_file.add(cell)
            elif self.unit_values.get(fs) is True:
                self.proven_file = cell
                self.proven_safe.add(cell)
                if self.unit_values.get(ms) is None:
                    self.add_clause([neg_lit(ms)])
                    self.unit_values[ms] = False

        # If only 1 file candidate remains, prove File_cell by resolution against at-least-one clause
        candidates = [c for c in ALL_CELLS if c not in self.eliminated_file]
        if len(candidates) == 1 and self.proven_file is None:
            fcell = candidates[0]
            self.proven_file = fcell
            self.add_clause([pos_lit(sym("File", fcell))])
            self.add_clause([neg_lit(sym("Mine", fcell))])
            self.proven_safe.add(fcell)
            self.unit_values[sym("File", fcell)] = True
            self.unit_values[sym("Mine", fcell)] = False
            self.last_proofs.append(
                f"Resolution (File Elimination): 63 File_r_c negated + AtLeastOneFile "
                f"|- File_{fcell[0]}_{fcell[1]} & ~Mine_{fcell[0]}_{fcell[1]}"
            )

        # 2. Bounded frontier model checking for coupled tremor constraints + 3..5 mines bound
        self._frontier_model_check()

    def _frontier_model_check(self):
        """
        Exact model checking over coupled unknown frontier cells adjacent to Tremor=True cells,
        respecting all active Tremor clauses and global 3 <= total_mines <= 5 bounds.
        """
        self.exact_mine_probs = {}
        active_disj = []
        frontier_vars = set()
        for src, nbrs in self.tremor_disjunctions:
            # Skip already satisfied (a known mine in nbrs)
            if any(n in self.proven_mines for n in nbrs):
                continue
            rem = [n for n in nbrs if n not in self.proven_safe]
            if rem:
                active_disj.append(set(rem))
                frontier_vars.update(rem)

        if not frontier_vars:
            return

        # Connected components of frontier variables via shared tremor clauses
        adj = {v: set() for v in frontier_vars}
        for cl in active_disj:
            cl_list = list(cl)
            for i in range(len(cl_list)):
                for j in range(i + 1, len(cl_list)):
                    adj[cl_list[i]].add(cl_list[j])
                    adj[cl_list[j]].add(cl_list[i])

        visited = set()
        components = []
        for v in sorted(frontier_vars):
            if v in visited:
                continue
            comp = []
            q = deque([v])
            visited.add(v)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            comp_clauses = [cl for cl in active_disj if cl.issubset(comp)]
            components.append((sorted(comp), comp_clauses))

        known_mines = len(self.proven_mines)
        unconstrained_count = len([
            c for c in ALL_CELLS
            if c not in self.proven_safe and c not in self.proven_mines and c not in frontier_vars
        ])

        # Compute min mines required by other components to tighten global max budget
        comp_models = []
        for comp_vars, comp_clauses in components:
            if len(comp_vars) > 16:
                # Too large for full enumeration: skip exact enumeration for this component
                comp_models.append((comp_vars, None))
                continue
            valid = []
            n_vars = len(comp_vars)
            # Backtracking enumeration with pruning
            idx_map = {v: i for i, v in enumerate(comp_vars)}
            clause_idx = [tuple(idx_map[v] for v in cl) for cl in comp_clauses]

            def backtrack(i, assign, mines_so_far):
                if known_mines + mines_so_far > MAX_MINES:
                    return
                # Early check any clause whose max index < i
                for c_idxs in clause_idx:
                    if all(idx < i for idx in c_idxs):
                        if not any(assign[idx] == 1 for idx in c_idxs):
                            return
                if i == n_vars:
                    valid.append((mines_so_far, tuple(assign)))
                    return
                assign.append(0)
                backtrack(i + 1, assign, mines_so_far)
                assign.pop()
                assign.append(1)
                backtrack(i + 1, assign, mines_so_far + 1)
                assign.pop()

            backtrack(0, [], 0)
            comp_models.append((comp_vars, valid))

        # Determine min mines per component (at least 1 if component has clauses)
        min_mines_comp = []
        for comp_vars, models in comp_models:
            if models:
                min_mines_comp.append(min(m for m, _ in models))
            else:
                min_mines_comp.append(1)
        total_min_others = sum(min_mines_comp)

        new_deductions = False
        for c_i, (comp_vars, models) in enumerate(comp_models):
            if not models:
                continue
            other_min = total_min_others - min_mines_comp[c_i]
            max_here = MAX_MINES - known_mines - other_min
            # Filter by global mine count feasibility
            feasible = [
                assign for m_cnt, assign in models
                if m_cnt <= max_here and known_mines + m_cnt + other_min + unconstrained_count >= MIN_MINES
            ]
            if not feasible:
                continue
            n_models = len(feasible)
            for v_idx, cell in enumerate(comp_vars):
                mine_count = sum(a[v_idx] for a in feasible)
                self.exact_mine_probs[cell] = mine_count / n_models
                if mine_count == 0 and cell not in self.proven_safe:
                    self.proven_safe.add(cell)
                    self.add_clause([neg_lit(sym("Mine", cell))])
                    self.unit_values[sym("Mine", cell)] = False
                    self.last_proofs.append(
                        f"Bounded Model Checking ({n_models} valid models): "
                        f"Mine_{cell[0]}_{cell[1]} is FALSE in all models => Safe {cell}"
                    )
                    new_deductions = True
                elif mine_count == n_models and cell not in self.proven_mines:
                    self.proven_mines.add(cell)
                    self.eliminated_file.add(cell)
                    self.add_clause([pos_lit(sym("Mine", cell))])
                    self.add_clause([neg_lit(sym("File", cell))])
                    self.unit_values[sym("Mine", cell)] = True
                    self.unit_values[sym("File", cell)] = False
                    self.last_proofs.append(
                        f"Bounded Model Checking ({n_models} valid models): "
                        f"Mine_{cell[0]}_{cell[1]} is TRUE in all models => Mine at {cell}"
                    )
                    new_deductions = True

        # Also check if max_mines reached globally => every remaining unconstrained cell is safe!
        if known_mines + sum(min_mines_comp) == MAX_MINES:
            for cell in ALL_CELLS:
                if cell not in self.proven_safe and cell not in self.proven_mines and cell not in frontier_vars:
                    self.proven_safe.add(cell)
                    self.add_clause([neg_lit(sym("Mine", cell))])
                    self.unit_values[sym("Mine", cell)] = False
                    self.last_proofs.append(
                        f"Global Mine Bound (MAX={MAX_MINES}): All {MAX_MINES} mines accounted for => Safe {cell}"
                    )
                    new_deductions = True

        if new_deductions:
            # Re-run unit propagation in case new proven mines/safe cells unlock file elimination
            candidates = [c for c in ALL_CELLS if c not in self.eliminated_file]
            if len(candidates) == 1 and self.proven_file is None:
                self._propagate_and_infer()

    def prove_by_resolution(self, target_lit, max_steps=1500):
        """
        Propositional resolution refutation on relevant clauses using unit-preference:
        Tests KB & ~target_lit |- EmptyClause without using a pre-cached
        unit clause for `target_lit` itself, so the proof shows the underlying
        multi-clause derivation.
        Returns (proven: bool, proof_steps: list[str]).
        """
        target_unit = frozenset([target_lit])
        relevant = sorted(
            (c for c in self.clauses if len(c) <= 9 and c != target_unit),
            key=len,
        )
        neg_target = frozenset([negate_lit(target_lit)])
        if neg_target in relevant:
            return False, []

        clauses = list(relevant)
        seen = set(clauses)
        clauses.append(neg_target)
        seen.add(neg_target)
        # Unit-preference worklist: focus on clauses derived from ~target_lit
        sos = [neg_target]
        parents = {neg_target: "Negated Goal"}
        for c in relevant:
            parents[c] = "KB Axiom"

        steps = 0
        while sos and steps < max_steps:
            # Pop shortest clause in set-of-support (unit-preference resolution)
            sos.sort(key=len)
            c1 = sos.pop(0)
            for lit in c1:
                comp = negate_lit(lit)
                for c2 in clauses:
                    if comp not in c2:
                        continue
                    steps += 1
                    resolvent = (c1 - {lit}) | (c2 - {comp})
                    if any(negate_lit(x) in resolvent for x in resolvent):
                        continue
                    if len(resolvent) == 0:
                        trace = self._reconstruct_res_trace(c1, c2, resolvent, parents)
                        return True, trace
                    if len(resolvent) <= 6 and resolvent not in seen:
                        seen.add(resolvent)
                        clauses.append(resolvent)
                        parents[resolvent] = (c1, c2)
                        sos.append(resolvent)
                        if len(resolvent) == 1:
                            break
        return False, []

    def _reconstruct_res_trace(self, c1, c2, final, parents):
        lines = []
        visited = set()

        def walk(cl):
            if cl in visited:
                return
            visited.add(cl)
            p = parents.get(cl, "KB")
            if isinstance(p, tuple):
                walk(p[0])
                walk(p[1])
                lines.append(f"  Resolve {fmt_clause(p[0])} + {fmt_clause(p[1])} => {fmt_clause(cl)}")

        walk(c1)
        walk(c2)
        lines.append(f"  Resolve {fmt_clause(c1)} + {fmt_clause(c2)} => {fmt_clause(final)} [QED]")
        return lines

    # ---- ASK interface -------------------------------------------------
    def ask_safe(self):
        return set(self.proven_safe)

    def ask_mines(self):
        return set(self.proven_mines)

    def ask_file_candidates(self):
        if self.proven_file is not None:
            return {self.proven_file}
        return {c for c in ALL_CELLS if c not in self.eliminated_file}

    def ask_cell(self, cell):
        if cell in self.proven_safe:
            return "SAFE"
        if cell in self.proven_mines:
            return "MINE"
        return "UNKNOWN"
