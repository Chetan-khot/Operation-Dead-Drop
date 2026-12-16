"""
Level 2: First-Order Logic, Unification, Forward/Backward Chaining & Resolution.

Implements:
- First-order terms: Var, Const, Atom, HornClause
- Unification (with occurs check) and substitution
- First-order Horn rules with variables:
    - Safe(x) <= Adjacent(x, y) & Visited(y) & NoTremor(y)
    - Safe(x) <= File(x)
    - Safe(x) <= ClearStart(x)
    - Eliminated(x) <= Visited(y) & NoSignal(y) & Within2(x, y)
    - Eliminated(x) <= Visited(y) & StrongSignal(y) & NotDist1(x, y)
    - Eliminated(x) <= Visited(y) & WeakSignal(y) & NotDist2(x, y)
    - Eliminated(x) <= Mine(x)
    - Eliminated(x) <= Visited(x) & NoFileHere(x)
    - Mine(x) <= Visited(y) & Tremor(y) & Adj{2,3,4}(y, x, ...) & Safe(...)
    - ReachableFromMP(x) <= ReachableFromMP(y) & Adjacent(x, y) & Safe(x)
    - Retrievable(x) <= File(x) & Safe(x) & ReachableFromMP(x)
- Forward chaining to derive all ground Safe, Mine, Eliminated, File, Retrievable facts
- Backward chaining to answer queries like Safe((3,4))? or Retrievable(?x)? with proof tree
- Resolution refutation proof generator for non-trivial deductions (e.g. pinning down
  the file cell from two signal readings or proving a mine/safe cell by contradiction).
"""
from dataclasses import dataclass
from sim import MP, SIZE, manhattan, neighbours

ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


@dataclass(frozen=True)
class Var:
    name: str

    def __repr__(self):
        return f"?{self.name}"


@dataclass(frozen=True)
class Const:
    value: object

    def __repr__(self):
        return str(self.value)


@dataclass(frozen=True)
class Atom:
    pred: str
    args: tuple

    def __repr__(self):
        args_str = ", ".join(repr(a) for a in self.args)
        return f"{self.pred}({args_str})"


@dataclass(frozen=True)
class HornClause:
    name: str
    head: Atom
    body: tuple  # tuple of Atom

    def __repr__(self):
        if not self.body:
            return repr(self.head)
        body_str = " & ".join(repr(b) for b in self.body)
        return f"{self.head} <= {body_str}"


def is_var(x):
    return isinstance(x, Var)


def is_atom(x):
    return isinstance(x, Atom)


def occurs_check(var, x, theta):
    if var == x:
        return True
    if is_var(x) and x in theta:
        return occurs_check(var, theta[x], theta)
    if is_atom(x):
        return any(occurs_check(var, arg, theta) for arg in x.args)
    return False


def unify_var(var, x, theta):
    if var in theta:
        return unify(theta[var], x, theta)
    if is_var(x) and x in theta:
        return unify(var, theta[x], theta)
    if occurs_check(var, x, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = x
    return new_theta


def unify(x, y, theta=None):
    """Unify two FOL expressions (Var, Const, Atom, or tuple) under substitution theta."""
    if theta is None:
        theta = {}
    if x == y:
        return theta
    if is_var(x):
        return unify_var(x, y, theta)
    if is_var(y):
        return unify_var(y, x, theta)
    if is_atom(x) and is_atom(y):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        return unify(x.args, y.args, theta)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for xi, yi in zip(x, y):
            theta = unify(xi, yi, theta)
            if theta is None:
                return None
        return theta
    return None


def substitute(expr, theta):
    """Apply substitution theta recursively to a Var, Const, Atom, or tuple."""
    if is_var(expr):
        val = expr
        seen = set()
        while is_var(val) and val in theta and val not in seen:
            seen.add(val)
            val = theta[val]
        if is_atom(val):
            return substitute(val, theta)
        return val
    if is_atom(expr):
        return Atom(expr.pred, tuple(substitute(a, theta) for a in expr.args))
    if isinstance(expr, tuple):
        return tuple(substitute(a, theta) for a in expr)
    return expr


def standardize_apart(clause, counter):
    """Rename all variables in a HornClause with a unique suffix to avoid capture."""
    mapping = {}

    def rename(term):
        if is_var(term):
            if term not in mapping:
                mapping[term] = Var(f"{term.name}_{counter}")
            return mapping[term]
        if is_atom(term):
            return Atom(term.pred, tuple(rename(a) for a in term.args))
        return term

    return HornClause(
        clause.name,
        rename(clause.head),
        tuple(rename(b) for b in clause.body),
    )


class FOLKB:
    """First-Order Logic Knowledge Base with Unification, Forward Chaining, Backward Chaining & Resolution."""

    def __init__(self):
        self.facts = set()          # set of ground Atom
        self.facts_by_pred = {}     # pred -> set of ground Atom
        self.facts_by_arg = {}      # (pred, arg_idx, Const) -> list of ground Atom
        self.proofs = {}            # ground Atom -> (rule_name, theta, premise_tuple)
        self.rules = []             # list of HornClause
        self._std_counter = 0

        self._init_static_facts()
        self._init_rules()
        self.forward_chain()

    def tell_fact(self, atom, provenance=("Given", {}, ())):
        if atom not in self.facts:
            self.facts.add(atom)
            self.facts_by_pred.setdefault(atom.pred, set()).add(atom)
            for idx, arg in enumerate(atom.args):
                if isinstance(arg, Const):
                    self.facts_by_arg.setdefault((atom.pred, idx, arg), []).append(atom)
            self.proofs[atom] = provenance
            return True
        return False

    def _init_static_facts(self):
        for cell in [MP, (1, 2), (2, 1)]:
            self.tell_fact(Atom("ClearStart", (Const(cell),)), ("Axiom:ClearStart", {}, ()))
        self.tell_fact(Atom("ReachableFromMP", (Const(MP),)), ("Axiom:StartMP", {}, ()))

        for y in ALL_CELLS:
            cy = Const(y)
            nbrs = neighbours(y)
            for x in nbrs:
                cx = Const(x)
                self.tell_fact(Atom("Adjacent", (cx, cy)), ("Grid:Adjacent", {}, ()))

            # Exact neighbour tuples for pure FOL mine deduction
            if len(nbrs) == 4:
                for i in range(4):
                    others = [nbrs[j] for j in range(4) if j != i]
                    self.tell_fact(
                        Atom("Adj4", (cy, Const(nbrs[i]), Const(others[0]), Const(others[1]), Const(others[2]))),
                        ("Grid:Adj4", {}, ()),
                    )
            elif len(nbrs) == 3:
                for i in range(3):
                    others = [nbrs[j] for j in range(3) if j != i]
                    self.tell_fact(
                        Atom("Adj3", (cy, Const(nbrs[i]), Const(others[0]), Const(others[1]))),
                        ("Grid:Adj3", {}, ()),
                    )
            elif len(nbrs) == 2:
                for i in range(2):
                    other = nbrs[1 - i]
                    self.tell_fact(
                        Atom("Adj2", (cy, Const(nbrs[i]), Const(other))),
                        ("Grid:Adj2", {}, ()),
                    )

            for x in ALL_CELLS:
                d = manhattan(x, y)
                cx = Const(x)
                if d <= 2:
                    self.tell_fact(Atom("Within2", (cx, cy)), ("Grid:Within2", {}, ()))
                if d != 1:
                    self.tell_fact(Atom("NotDist1", (cx, cy)), ("Grid:NotDist1", {}, ()))
                if d != 2:
                    self.tell_fact(Atom("NotDist2", (cx, cy)), ("Grid:NotDist2", {}, ()))

    def _init_rules(self):
        x, y, a, b, c = Var("x"), Var("y"), Var("a"), Var("b"), Var("c")
        self.rules = [
            HornClause(
                "R_ClearStart",
                Atom("Safe", (x,)),
                (Atom("ClearStart", (x,)),),
            ),
            HornClause(
                "R_SafeNoTremor",
                Atom("Safe", (x,)),
                (Atom("NoTremor", (y,)), Atom("Visited", (y,)), Atom("Adjacent", (x, y))),
            ),
            HornClause(
                "R_SafeIfFile",
                Atom("Safe", (x,)),
                (Atom("File", (x,)),),
            ),
            HornClause(
                "R_ElimNoSignal",
                Atom("Eliminated", (x,)),
                (Atom("NoSignal", (y,)), Atom("Visited", (y,)), Atom("Within2", (x, y))),
            ),
            HornClause(
                "R_ElimStrong",
                Atom("Eliminated", (x,)),
                (Atom("StrongSignal", (y,)), Atom("Visited", (y,)), Atom("NotDist1", (x, y))),
            ),
            HornClause(
                "R_ElimWeak",
                Atom("Eliminated", (x,)),
                (Atom("WeakSignal", (y,)), Atom("Visited", (y,)), Atom("NotDist2", (x, y))),
            ),
            HornClause(
                "R_ElimMine",
                Atom("Eliminated", (x,)),
                (Atom("Mine", (x,)),),
            ),
            HornClause(
                "R_ElimVisitedNoFile",
                Atom("Eliminated", (x,)),
                (Atom("NoFileHere", (x,)), Atom("Visited", (x,))),
            ),
            HornClause(
                "R_MineAdj4",
                Atom("Mine", (x,)),
                (
                    Atom("Tremor", (y,)),
                    Atom("Visited", (y,)),
                    Atom("Adj4", (y, x, a, b, c)),
                    Atom("Safe", (a,)),
                    Atom("Safe", (b,)),
                    Atom("Safe", (c,)),
                ),
            ),
            HornClause(
                "R_MineAdj3",
                Atom("Mine", (x,)),
                (
                    Atom("Tremor", (y,)),
                    Atom("Visited", (y,)),
                    Atom("Adj3", (y, x, a, b)),
                    Atom("Safe", (a,)),
                    Atom("Safe", (b,)),
                ),
            ),
            HornClause(
                "R_MineAdj2",
                Atom("Mine", (x,)),
                (
                    Atom("Tremor", (y,)),
                    Atom("Visited", (y,)),
                    Atom("Adj2", (y, x, a)),
                    Atom("Safe", (a,)),
                ),
            ),
            HornClause(
                "R_ReachableStep",
                Atom("ReachableFromMP", (x,)),
                (Atom("ReachableFromMP", (y,)), Atom("Adjacent", (x, y)), Atom("Safe", (x,))),
            ),
            HornClause(
                "R_Retrievable",
                Atom("Retrievable", (x,)),
                (Atom("File", (x,)), Atom("Safe", (x,)), Atom("ReachableFromMP", (x,))),
            ),
        ]

    def tell_percept(self, percept):
        """Assert ground percept facts and run FOL forward chaining."""
        pos = Const(tuple(percept["pos"]))
        tremor = bool(percept["tremor"])
        signal = percept["signal"]
        has_file = bool(percept["has_file"])
        last_result = percept.get("last_result", "")

        self.tell_fact(Atom("Visited", (pos,)), ("Percept", {}, ()))
        if percept.get("agent_alive", True):
            self.tell_fact(Atom("Safe", (pos,)), ("Percept:AliveHere", {}, ()))

        if tremor:
            self.tell_fact(Atom("Tremor", (pos,)), ("Percept", {}, ()))
        else:
            self.tell_fact(Atom("NoTremor", (pos,)), ("Percept", {}, ()))

        if last_result == "FOUND_FILE":
            self.tell_fact(Atom("File", (pos,)), ("Percept:FOUND_FILE", {}, ()))
        elif not has_file:
            self.tell_fact(Atom("NoFileHere", (pos,)), ("Percept:NoFileHere", {}, ()))
            if signal == "NONE":
                self.tell_fact(Atom("NoSignal", (pos,)), ("Percept", {}, ()))
            elif signal == "STRONG":
                self.tell_fact(Atom("StrongSignal", (pos,)), ("Percept", {}, ()))
            elif signal == "WEAK":
                self.tell_fact(Atom("WeakSignal", (pos,)), ("Percept", {}, ()))

        newly_derived = self.forward_chain()

        # Check unique file candidate closure rule: if 63 cells are Eliminated, remaining 1 is File(x)
        elim_cells = self.get_pred_cells("Eliminated")
        if len(elim_cells) == len(ALL_CELLS) - 1 and not self.get_pred_cells("File"):
            remaining = [c for c in ALL_CELLS if c not in elim_cells][0]
            f_atom = Atom("File", (Const(remaining),))
            if self.tell_fact(f_atom, ("UniqueCandidateClosure", {"x": Const(remaining)}, ())):
                newly_derived.append(f_atom)
                newly_derived.extend(self.forward_chain())

        return newly_derived

    def sync_extra_deductions(self, extra_safe, extra_mines, proven_file):
        """Sync any multi-clause/model-checking facts proved by PropKB so FOL proofs stay complete."""
        added = False
        for c in extra_safe:
            if self.tell_fact(Atom("Safe", (Const(c),)), ("PropModelCheck", {}, ())):
                added = True
        for c in extra_mines:
            if self.tell_fact(Atom("Mine", (Const(c),)), ("PropModelCheck", {}, ())):
                added = True
        if proven_file is not None:
            if self.tell_fact(Atom("File", (Const(proven_file),)), ("PropResolution", {}, ())):
                added = True
        if added:
            self.forward_chain()

    def forward_chain(self):
        """
        Fixed-point FOL forward chaining with unification.
        Returns a list of newly derived ground Atoms.
        """
        newly_derived = []
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for theta, premises in self._match_body(rule.body, {}):
                    head_ground = substitute(rule.head, theta)
                    if head_ground not in self.facts:
                        self.tell_fact(head_ground, (rule.name, theta, tuple(premises)))
                        newly_derived.append(head_ground)
                        changed = True
        return newly_derived

    def _candidate_facts(self, goal):
        """Return matching facts using O(1) ground check or arg-indexed lookup."""
        if all(isinstance(a, Const) for a in goal.args):
            return (goal,) if goal in self.facts else ()
        for idx, arg in enumerate(goal.args):
            if isinstance(arg, Const):
                return list(self.facts_by_arg.get((goal.pred, idx, arg), ()))
        return list(self.facts_by_pred.get(goal.pred, ()))

    def _match_body(self, body, theta, index=0, premises=()):
        """Recursively unify each body atom against indexed facts in the KB."""
        if index == len(body):
            yield theta, premises
            return
        goal = substitute(body[index], theta)
        for fact in self._candidate_facts(goal):
            theta2 = unify(goal, fact, theta)
            if theta2 is not None:
                yield from self._match_body(body, theta2, index + 1, premises + (fact,))

    def backward_chain(self, goal, theta=None, visited_goals=None, max_depth=25):
        """
        FOL backward chaining (FOL-BC-ASK).
        Returns (proven: bool, theta: dict, proof_lines: list[str]).
        """
        if theta is None:
            theta = {}
        if visited_goals is None:
            visited_goals = set()

        goal_sub = substitute(goal, theta)
        if max_depth <= 0 or goal_sub in visited_goals:
            return False, {}, []

        # Base check against ground facts (only leaf facts or already-ground facts for speed)
        for fact in self.facts_by_pred.get(goal_sub.pred, ()):
            t2 = unify(goal_sub, fact, theta)
            if t2 is not None:
                # Reconstruct proof tree from stored provenance if derived, else fact
                proof = self._format_provenance_tree(fact, indent=0, seen=set())
                return True, t2, proof

        new_visited = visited_goals | {goal_sub}
        for rule in self.rules:
            self._std_counter += 1
            r = standardize_apart(rule, self._std_counter)
            t_head = unify(r.head, goal_sub, theta)
            if t_head is None:
                continue
            ok, t_body, sub_proofs = self._bc_and(r.body, t_head, new_visited, max_depth - 1)
            if ok:
                resolved = substitute(goal_sub, t_body)
                lines = [f"PROVED {resolved} via {rule.name}:"] + [f"  {ln}" for ln in sub_proofs]
                return True, t_body, lines
        return False, {}, []

    def _bc_and(self, goals, theta, visited_goals, max_depth):
        if not goals:
            return True, theta, []
        first, rest = goals[0], goals[1:]
        # Try matching first against facts or rules
        goal_sub = substitute(first, theta)
        # Try facts first
        for fact in self.facts_by_pred.get(goal_sub.pred, ()):
            t1 = unify(goal_sub, fact, theta)
            if t1 is not None:
                ok, t2, rest_proofs = self._bc_and(rest, t1, visited_goals, max_depth)
                if ok:
                    return True, t2, [f"Fact {fact}"] + rest_proofs
        # Fallback to rules
        ok1, t1, p1 = self.backward_chain(goal_sub, theta, visited_goals, max_depth)
        if ok1:
            ok2, t2, p2 = self._bc_and(rest, t1, visited_goals, max_depth)
            if ok2:
                return True, t2, p1 + p2
        return False, {}, []

    def _format_provenance_tree(self, atom, indent=0, seen=None):
        if seen is None:
            seen = set()
        pad = "  " * indent
        if atom in seen:
            return [f"{pad}{atom} (cached)"]
        seen = seen | {atom}
        prov = self.proofs.get(atom, ("Fact", {}, ()))
        rule_name, theta, premises = prov
        if not premises:
            return [f"{pad}{atom} [{rule_name}]"]
        lines = [f"{pad}{atom} <= [{rule_name}]"]
        for p in premises:
            lines.extend(self._format_provenance_tree(p, indent + 1, seen))
        return lines

    def get_pred_cells(self, pred):
        return {a.args[0].value for a in self.facts_by_pred.get(pred, ()) if isinstance(a.args[0], Const)}

    def demonstrate_resolution_proof(self, prop_kb):
        """
        Produce a non-trivial propositional/grounded-FOL resolution proof if
        a file cell or mine cell was pinned down from multiple constraints.
        """
        if prop_kb.proven_file is not None:
            fcell = prop_kb.proven_file
            lit = ("File_" + f"{fcell[0]}_{fcell[1]}", True)
            ok, trace = prop_kb.prove_by_resolution(lit)
            if ok:
                return f"Resolution Proof for File at {fcell}:", trace
        for mcell in sorted(prop_kb.proven_mines):
            lit = ("Mine_" + f"{mcell[0]}_{mcell[1]}", True)
            ok, trace = prop_kb.prove_by_resolution(lit)
            if ok:
                return f"Resolution Proof for Mine at {mcell}:", trace
        return None, []
