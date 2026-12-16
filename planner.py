"""
BFS Safe Path Planner & Calculated-Risk Decision Engine for Operation DEAD DROP.

Implements:
- Shortest-path Breadth-First Search (BFS) restricted to proven-safe cells.
- Information-gain + ML-guided target selection among reachable safe unvisited cells.
- Safe extraction route planning back to MP (preferring already-visited safe cells).
- Calculated-risk fallback when no proven-safe unvisited cell can advance the mission.
"""
from collections import deque
from sim import DIRS, MP, SIZE, manhattan, neighbours

DIR_ORDER = ["N", "E", "S", "W"]


def bfs_shortest_path(start, goals, passable, preferred=None):
    """
    Breadth-First Search from `start` to any cell in `goals` using only `passable` cells.
    Returns (path_cells, actions) where path_cells includes `start` and the reached goal,
    or (None, None) if unreachable.
    When `preferred` is provided (e.g., already-visited cells for return trip),
    neighbours in `preferred` are explored first at each BFS layer.
    """
    if not goals:
        return None, None
    goal_set = set(goals)
    if start in goal_set:
        return [start], []

    q = deque([start])
    parent = {start: None}
    parent_act = {}

    while q:
        cur = q.popleft()
        r, c = cur
        ordered_dirs = list(DIR_ORDER)
        if preferred is not None:
            ordered_dirs.sort(
                key=lambda d: 0 if (r + DIRS[d][0], c + DIRS[d][1]) in preferred else 1
            )
        for d in ordered_dirs:
            dr, dc = DIRS[d]
            nxt = (r + dr, c + dc)
            if not (1 <= nxt[0] <= SIZE and 1 <= nxt[1] <= SIZE):
                continue
            if nxt in parent or nxt not in passable:
                continue
            parent[nxt] = cur
            parent_act[nxt] = d
            if nxt in goal_set:
                # Reconstruct path
                cells = []
                acts = []
                node = nxt
                while node != start:
                    cells.append(node)
                    acts.append(("MOVE", parent_act[node]))
                    node = parent[node]
                cells.append(start)
                cells.reverse()
                acts.reverse()
                return cells, acts
            q.append(nxt)
    return None, None


def bfs_all_reachable(start, passable):
    """Return dict {cell: bfs_distance} for all cells in `passable` reachable from `start`."""
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in neighbours(cur):
            if nxt in passable and nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)
    return dist


def expected_file_elimination_gain(cell, file_candidates, p_file):
    """
    Expected number of file candidates ruled out by receiving a signal reading at `cell`,
    weighted by the current belief P(File) distribution.
    """
    if len(file_candidates) <= 1:
        return 0.0
    g1 = [c for c in file_candidates if manhattan(cell, c) == 1]
    g2 = [c for c in file_candidates if manhattan(cell, c) == 2]
    g3 = [c for c in file_candidates if manhattan(cell, c) >= 3]
    n_tot = len(file_candidates)
    expected_rem = 0.0
    for grp in (g1, g2, g3):
        if grp:
            prob_g = sum(p_file.get(c, 0.0) for c in grp)
            expected_rem += prob_g * len(grp)
    # Fallback uniform expectation if p_file sums to 0
    if sum(p_file.get(c, 0.0) for c in file_candidates) <= 1e-9:
        expected_rem = sum(len(grp) ** 2 for grp in (g1, g2, g3)) / n_tot
    return max(0.0, n_tot - expected_rem)


def choose_next_action(pos, has_file, actions_left, prop_kb, intel_engine):
    """
    Decide the next action plus a structured decision explanation dictionary.
    Prioritizes:
      1. EXTRACT if at MP with file.
      2. BFS safe return to MP (preferring visited cells) if carrying the file.
      3. BFS to proven file cell if it is proven safe and reachable.
      4. BFS to best reachable proven-safe unvisited cell (combining file info gain,
         mine-frontier probing, and ML P_file guidance).
      5. Calculated risk (lowest P_mine frontier cell) ONLY if no proven-safe
         unvisited cell is reachable.
    """
    proven_safe = prop_kb.ask_safe()
    visited = prop_kb.visited_cells
    file_candidates = prop_kb.ask_file_candidates()

    # 1 & 2. Carrying the file -> return to MP and EXTRACT
    if has_file:
        if pos == MP:
            return ("EXTRACT",), {
                "mode": "EXTRACT",
                "target": MP,
                "reason": "At MP (1,1) carrying the classified file.",
                "risky": False,
            }
        path, acts = bfs_shortest_path(pos, {MP}, proven_safe, preferred=visited)
        return acts[0], {
            "mode": "RETURN_TO_MP",
            "target": MP,
            "path_len": len(acts),
            "reason": f"BFS along proven-safe cells (preferring visited) to MP; {len(acts)} steps left.",
            "risky": False,
        }

    # 3. Proven file cell is safe and reachable -> go straight to it
    if prop_kb.proven_file is not None and prop_kb.proven_file in proven_safe:
        path, acts = bfs_shortest_path(pos, {prop_kb.proven_file}, proven_safe)
        if acts:
            return acts[0], {
                "mode": "RETRIEVE_PROVEN_FILE",
                "target": prop_kb.proven_file,
                "path_len": len(acts),
                "reason": f"File uniquely proven at {prop_kb.proven_file} and safe; BFS distance {len(acts)}.",
                "risky": False,
            }

    # 4. Explore reachable proven-safe unvisited cells
    reachable_dists = bfs_all_reachable(pos, proven_safe)
    safe_unvisited = [c for c in reachable_dists if c not in visited]

    if safe_unvisited:
        top_file = intel_engine.top_file_cell()
        best_target = None
        best_score = -1e9
        best_detail = ""

        # Check if any safe_unvisited cell IS a file candidate with strong belief
        for u in safe_unvisited:
            d_bfs = reachable_dists[u]
            p_f = intel_engine.p_file.get(u, 0.0)
            f_gain = expected_file_elimination_gain(u, file_candidates, intel_engine.p_file)
            # Unknown neighbours that stepping on u might clear or constrain
            unk_nbrs = sum(
                1 for n in neighbours(u)
                if n not in proven_safe and n not in prop_kb.proven_mines
            )
            # Progress toward top ML/posterior file hotspot
            d_to_top = manhattan(u, top_file)
            # Utility balances immediate file probability, info gain, frontier probing, and step cost
            score = (
                40.0 * p_f
                + 0.45 * f_gain
                + 1.2 * unk_nbrs
                - 0.9 * d_bfs
                - 1.1 * d_to_top
            )
            if score > best_score:
                best_score = score
                best_target = u
                best_detail = (
                    f"Safe target {u}: P(File)={p_f:.3f}, E[FileElim]={f_gain:.1f}, "
                    f"unk_nbrs={unk_nbrs}, bfs_dist={d_bfs}, dist_to_hotspot({top_file})={d_to_top}"
                )

        path, acts = bfs_shortest_path(pos, {best_target}, proven_safe)
        return acts[0], {
            "mode": "SAFE_EXPLORE",
            "target": best_target,
            "path_len": len(acts),
            "reason": best_detail,
            "risky": False,
        }

    # 5. No proven-safe unvisited cells left -> Calculated Risk!
    # Frontier = cells adjacent to a reachable proven-safe cell that are not proven mines
    frontier = set()
    for s in reachable_dists:
        for n in neighbours(s):
            if n not in proven_safe and n not in prop_kb.proven_mines:
                frontier.add(n)

    if frontier:
        top_file = intel_engine.top_file_cell()
        best_risky = None
        best_key = None
        for u in sorted(frontier):
            p_m = intel_engine.p_mine.get(u, 0.5)
            p_f = intel_engine.p_file.get(u, 0.0)
            # Distance from pos to an adjacent safe cell + 1
            adj_safe_dists = [reachable_dists[n] for n in neighbours(u) if n in reachable_dists]
            d_step = min(adj_safe_dists) + 1
            d_to_top = manhattan(u, top_file)
            # Minimize P_mine primarily, then maximize P_file, then minimize distance to hotspot & travel
            key = (round(p_m, 4), -round(p_f, 4), d_to_top, d_step)
            if best_key is None or key < best_key:
                best_key = key
                best_risky = u

        p_m_best = intel_engine.p_mine.get(best_risky, 0.5)
        p_f_best = intel_engine.p_file.get(best_risky, 0.0)
        passable_with_target = proven_safe | {best_risky}
        path, acts = bfs_shortest_path(pos, {best_risky}, passable_with_target)
        return acts[0], {
            "mode": "CALCULATED_RISK",
            "target": best_risky,
            "p_mine": p_m_best,
            "p_file": p_f_best,
            "reason": (
                f"No proven-safe unvisited cells reachable. Taking lowest-risk frontier step "
                f"toward {best_risky} (P(Mine)={p_m_best:.3f}, P(File)={p_f_best:.3f})."
            ),
            "risky": True,
        }

    # Absolute fallback (should never trigger on valid 8x8 maps)
    for d in DIR_ORDER:
        dr, dc = DIRS[d]
        nxt = (pos[0] + dr, pos[1] + dc)
        if 1 <= nxt[0] <= SIZE and 1 <= nxt[1] <= SIZE:
            return ("MOVE", d), {
                "mode": "FALLBACK",
                "target": nxt,
                "reason": "Emergency fallback move.",
                "risky": True,
            }
    return ("EXTRACT",), {"mode": "FALLBACK", "target": pos, "reason": "No valid move.", "risky": False}
