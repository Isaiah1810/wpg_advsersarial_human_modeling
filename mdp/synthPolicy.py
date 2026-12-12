#!/usr/bin/env python3
"""
Synthesize a reward-maximizing strategy (scheduler) for a PRISM MDP with stormpy.

Works with both stormpy 1.x and stormpy 2.x (the 2.0 release renamed much of the API).

Usage examples
--------------
  # Maximize expected total reward (no target):
  python synthesize_policy.py poacher.nm --reward poached

  # Maximize expected reward accumulated until a labelled state is reached:
  python synthesize_policy.py poacher.nm --reward poached --target caught

  # Any custom PRISM-style property (should be an Rmax / Pmax query):
  python synthesize_policy.py poacher.nm --reward poached \
      --property 'R{"poached"}max=? [F "done"]'

  # Set undefined constants:
  python synthesize_policy.py poacher.nm --reward poached --constants "N=10,p=0.3"

The strategy is written to a file named `poacher_policy` (override with --output).
Each line maps one reachable state (by its variable valuation) to the chosen
action, plus the optimal expected reward from that state.
"""

import argparse
import json
import math
import re
import sys

import stormpy

STORMPY_2 = hasattr(stormpy, "parse_properties") and not hasattr(
    stormpy, "parse_properties_for_prism_program")


# --------------------------------------------------------------------------
# Small compatibility layer between stormpy 1.x and 2.x
# --------------------------------------------------------------------------
def _get(obj, name):
    """Return obj.name, calling it if it's a getter (2.x) or reading the attribute (1.x)."""
    if hasattr(obj, f"get_{name}"):
        return getattr(obj, f"get_{name}")()
    attr = getattr(obj, name)
    return attr() if callable(attr) else attr


def _has(obj, name):
    attr = getattr(obj, f"has_{name}")
    return attr() if callable(attr) else attr


def instantiate_constants(program, spec):
    if not spec:
        return program
    if STORMPY_2:
        return stormpy.instantiate_constants(program, spec)[0]
    # stormpy 1.x
    values = dict(kv.split("=", 1) for kv in spec.split(",") if kv.strip())
    manager = program.expression_manager
    mapping = {}
    for const in program.constants:
        if const.name not in values:
            continue
        raw = values.pop(const.name).strip()
        if const.type.is_boolean:
            expr = manager.create_boolean(raw.lower() in ("true", "1"))
        elif const.type.is_integer:
            expr = manager.create_integer(int(raw))
        else:
            expr = manager.create_rational(stormpy.Rational(raw))
        mapping[const.expression_variable] = expr
    if values:
        raise SystemExit(f"error: unknown constants: {list(values)}")
    return program.define_constants(mapping)


def parse_properties(prop_str, program):
    if STORMPY_2:
        return stormpy.parse_properties(prop_str, program)
    return stormpy.parse_properties_for_prism_program(prop_str, program)


def build_model(program, properties):
    formulas = [_get(p, "raw_formula") for p in properties]
    options = stormpy.BuilderOptions(formulas)
    options.set_build_state_valuations()
    options.set_build_all_labels()
    options.set_build_choice_labels()
    if hasattr(options, "set_build_choice_origins"):
        options.set_build_choice_origins()
    else:
        options.set_build_with_choice_origins()
    if STORMPY_2:
        return stormpy.build_model(program, options=options)
    return stormpy.build_sparse_model_with_options(program, options)


def state_valuation(valuations, state):
    if valuations is None:
        return {}
    as_json = valuations.to_json if hasattr(valuations, "to_json") else valuations.get_json
    return json.loads(str(as_json(state)))


def value_at(result, state):
    return result.get_value(state) if hasattr(result, "get_value") else result.at(state)


# --------------------------------------------------------------------------
# Fallback strategy construction for Rmax [C] (maximal expected total reward).
#
# Storm can compute the optimal values here, but refuses to export a scheduler
# when the model has end components in which no reward is collected (e.g. the
# poacher can wait / walk back and forth forever).  Simply picking the action
# that is greedy w.r.t. the optimal values is NOT enough in that situation: the
# greedy choice may keep the poacher in a zero-reward loop forever.  We therefore
#   * finite-value states: restrict to value-optimal actions and, among those,
#     pick one that provably makes progress towards collecting reward
#     (attractor construction);
#   * infinite-value states: steer into an end component that contains a
#     positive-reward choice and cycle through that choice forever.
# --------------------------------------------------------------------------
def _entry_value(e):
    v = e.value
    return float(v() if callable(v) else v)


def _model_arrays(model, reward_name):
    """Per-state row ranges, per-row successor lists and per-row rewards."""
    T = model.transition_matrix
    n = model.nr_states
    rows = [range(T.get_row_group_start(st), T.get_row_group_end(st)) for st in range(n)]
    succ = [[(e.column, _entry_value(e)) for e in T.get_row(r)] for r in range(T.nr_rows)]

    rm = model.get_reward_model(reward_name) if hasattr(model, "get_reward_model") \
        else model.reward_models[reward_name]
    if _has(rm, "transition_rewards"):
        raise SystemExit("error: transition rewards are not supported by the fallback; "
                         "use state or state-action rewards.")
    sa = list(rm.state_action_rewards) if _has(rm, "state_action_rewards") else None
    sr = list(rm.state_rewards) if _has(rm, "state_rewards") else None
    rew = [0.0] * T.nr_rows
    for st in range(n):
        for r in rows[st]:
            rew[r] = (float(sa[r]) if sa else 0.0) + (float(sr[st]) if sr else 0.0)
    return n, rows, succ, rew


def _sccs(nodes, edges):
    """Iterative Tarjan. nodes: iterable, edges: dict node -> iterable of nodes."""
    index, low, on_stack, stack, comps, counter = {}, {}, set(), [], [], [0]
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(edges.get(root, ())))]
        index[root] = low[root] = counter[0]; counter[0] += 1
        stack.append(root); on_stack.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1
                    stack.append(w); on_stack.add(w)
                    work.append((w, iter(edges.get(w, ()))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = set()
                while True:
                    w = stack.pop(); on_stack.discard(w); comp.add(w)
                    if w == v:
                        break
                comps.append(comp)
    return comps


def _maximal_end_components(n, rows, succ):
    """Return list of (states, choices) for each MEC."""
    choices = {st: set(rows[st]) for st in range(n)}
    states = set(range(n))
    while True:
        edges = {st: {t for r in choices[st] for t, _ in succ[r]} & states for st in states}
        comps = _sccs(states, edges)
        comp_of = {st: i for i, c in enumerate(comps) for st in c}
        changed = False
        for st in list(states):
            keep = {r for r in choices[st]
                    if all(t in states and comp_of.get(t) == comp_of[st] for t, _ in succ[r])}
            if keep != choices[st]:
                choices[st] = keep
                changed = True
            if not keep:
                states.discard(st)
                changed = True
        if not changed:
            return [(c, {r for st in c for r in choices[st]}) for c in comps]


def _attractor(candidates, target_choice, allowed, succ):
    """
    Positive-probability attractor. target_choice: dict state -> chosen row for
    states already in the target. allowed(state) yields rows usable at that state.
    Extends target_choice in place with a row that reaches the attracted set.
    """
    attracted = set(target_choice)
    frontier = True
    while frontier:
        frontier = False
        for st in candidates:
            if st in attracted:
                continue
            for r in allowed(st):
                if any(t in attracted for t, p in succ[r] if p > 0):
                    target_choice[st] = r
                    attracted.add(st)
                    frontier = True
                    break
    return target_choice


def construct_total_reward_strategy(model, result, reward_name, rel_tol):
    n, rows, succ, rew = _model_arrays(model, reward_name)
    V = [float(value_at(result, st)) for st in range(n)]
    inf_states = {st for st in range(n) if math.isinf(V[st])}
    fin_states = [st for st in range(n) if st not in inf_states]

    def q(r):
        return rew[r] + sum(p * V[t] for t, p in succ[r])

    choice = {}

    # ---- finite-value states ---------------------------------------------
    optimal = {}
    for st in fin_states:
        cand = [r for r in rows[st] if all(t not in inf_states for t, _ in succ[r])]
        if not cand:
            cand = list(rows[st])
        qs = {r: q(r) for r in cand}
        tol = rel_tol * max(1.0, abs(V[st]))
        opt = [r for r in cand if qs[r] >= V[st] - tol]
        optimal[st] = opt or [max(qs, key=qs.get)]
    zero_tol = rel_tol
    for st in fin_states:
        if V[st] <= zero_tol:                     # nothing to gain: any optimal action
            choice[st] = optimal[st][0]
        else:
            rewarding = [r for r in optimal[st] if rew[r] > 0]
            if rewarding:                         # collects reward right now
                choice[st] = max(rewarding, key=q)
    _attractor(fin_states, choice, lambda st: optimal[st], succ)
    for st in fin_states:                         # numerical leftovers
        choice.setdefault(st, max(optimal[st], key=q))

    # ---- infinite-value states -------------------------------------------
    if inf_states:
        good = {}
        for mec_states, mec_choices in _maximal_end_components(n, rows, succ):
            if not any(rew[r] > 0 for r in mec_choices):
                continue
            target = {}
            for st in mec_states:
                pos = [r for r in rows[st] if r in mec_choices and rew[r] > 0]
                if pos:
                    target[st] = pos[0]
            _attractor(mec_states, target,
                       lambda st, mc=mec_choices: [r for r in rows[st] if r in mc], succ)
            good.update(target)
        _attractor(inf_states, good, lambda st: list(rows[st]), succ)
        for st in inf_states:
            choice[st] = good.get(st, rows[st][0])

    return choice, V, succ, rew, inf_states


def evaluate_strategy(n, choice, succ, rew, inf_states, iters=100000, eps=1e-10):
    """Expected total reward of the strategy on finite-value states (value iteration)."""
    states = [st for st in range(n) if st not in inf_states]
    v = [0.0] * n
    for _ in range(iters):
        delta = 0.0
        for st in states:
            r = choice[st]
            nv = rew[r] + sum(p * v[t] for t, p in succ[r] if t not in inf_states)
            delta = max(delta, abs(nv - v[st]))
            v[st] = nv
        if delta < eps:
            break
    return v


# --------------------------------------------------------------------------
# Bounded reachability under the synthesized policy
# --------------------------------------------------------------------------
REACH_LABEL = "__policy_reach_goal"


def load_program(path, reach_expr):
    """
    Parse the PRISM file, adding a label for the reach expression (e.g. distance=0).

    The label is appended to the model source instead of being put into a property
    on purpose: if Storm sees `F distance=0` while building, it makes those states
    absorbing, which would change the reward-maximization problem.
    """
    if reach_expr is None:
        return stormpy.parse_prism_program(path)
    import os
    import tempfile
    with open(path) as f:
        src = f.read()
    src += f'\n\nlabel "{REACH_LABEL}" = ({reach_expr});\n'
    fd, tmp = tempfile.mkstemp(suffix=".nm")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(src)
        return stormpy.parse_prism_program(tmp)
    finally:
        os.remove(tmp)


def bounded_reach_under_policy(model, policy_rows, goal, steps):
    """
    P(reach goal within `steps` steps) for every state, when the poacher follows
    policy_rows: state -> {global row index: probability}.
    """
    T = model.transition_matrix
    succ = {}
    for dist in policy_rows.values():
        for r in dist:
            if r not in succ:
                succ[r] = [(e.column, _entry_value(e)) for e in T.get_row(r)]
    p = [1.0 if st in goal else 0.0 for st in range(model.nr_states)]
    for _ in range(steps):
        p = [1.0 if st in goal else
             sum(q * sum(pr * p[t] for t, pr in succ[r]) for r, q in policy_rows[st].items())
             for st in range(model.nr_states)]
    return p


# --------------------------------------------------------------------------
def build_property(reward, target, custom):
    if custom:
        return custom
    if target:
        # Target may be a label name or a full PRISM expression.
        tgt = target if any(c in target for c in "=<>&|!()") else f'"{target}"'
        return f'R{{"{reward}"}}max=? [F {tgt}]'
    # Expected total (unbounded cumulative) reward.
    return f'R{{"{reward}"}}max=? [C]'


def main():
    ap = argparse.ArgumentParser(description="Reward-maximizing strategy synthesis with stormpy")
    ap.add_argument("model", help="Path to the PRISM model file (.nm / .prism)")
    ap.add_argument("--reward", "-r", required=True, help="Name of the reward structure to maximize")
    ap.add_argument("--target", "-t", default=None,
                    help='Label (or PRISM expression) to reach: R{"r"}max=? [F target]. '
                         'Omit to maximize total reward R{"r"}max=? [C].')
    ap.add_argument("--property", "-p", default=None, help="Custom property string (overrides --target)")
    ap.add_argument("--constants", "-c", default="", help='Undefined constants, e.g. "N=10,p=0.3"')
    ap.add_argument("--output", "-o", default="poacher_policy", help="Output file (default: poacher_policy)")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="Relative tolerance for treating actions as optimal in the "
                         "total-reward fallback (default 1e-4)")
    ap.add_argument("--reach", default="distance=0",
                    help='PRISM expression (or label name) whose bounded reachability probability '
                         'is computed under the synthesized policy (default: "distance=0"). '
                         'Pass "" to skip.')
    ap.add_argument("--steps", type=int, default=200,
                    help="Step bound for the reachability probability (default: 200)")
    ap.add_argument("--json", action="store_true", help="Write the policy as JSON instead of plain text")
    args = ap.parse_args()

    # ---- Parse program ---------------------------------------------------
    reach_expr = args.reach.strip() or None
    reach_is_label = False
    if reach_expr is not None:
        plain = stormpy.parse_prism_program(args.model)
        reach_is_label = reach_expr.strip('"') in [lab.name for lab in plain.labels]
    try:
        program = load_program(args.model, None if reach_is_label else reach_expr)
    except Exception as exc:
        print(f"error: could not use --reach expression '{reach_expr}' with this model: {exc}",
              file=sys.stderr)
        return 1
    program = instantiate_constants(program, args.constants)

    if program.model_type.name != "MDP":
        print(f"warning: model type is {program.model_type.name}, expected MDP; "
              "a strategy is only meaningful for nondeterministic models.", file=sys.stderr)

    reward_names = [rm.name for rm in program.reward_models]
    if args.reward not in reward_names:
        print(f"error: reward structure '{args.reward}' not found. Available: {reward_names}",
              file=sys.stderr)
        return 1

    prop_str = build_property(args.reward, args.target, args.property)
    properties = parse_properties(prop_str, program)

    # ---- Build model (keep state valuations + action labels for output) --
    model = build_model(program, properties)
    print(f"Built {model.model_type}: {model.nr_states} states, "
          f"{model.nr_transitions} transitions, {model.nr_choices} choices")

    # ---- Model check and extract an optimal scheduler --------------------
    print(f"Checking: {prop_str}")
    result = stormpy.model_checking(model, properties[0], extract_scheduler=True)
    init = model.initial_states[0]
    print(f"Optimal expected reward from initial state: {value_at(result, init)}")

    is_total_max = re.search(r"max\s*=\s*\?\s*\[\s*C\s*\]", prop_str) is not None
    fallback_choice = None
    if _has(result, "scheduler"):
        scheduler = _get(result, "scheduler")
        if not scheduler.deterministic:
            print("note: scheduler is randomized; writing the full distribution.", file=sys.stderr)
        if not scheduler.memoryless:
            print("note: scheduler uses memory; writing the choices for memory state 0.", file=sys.stderr)
    elif is_total_max:
        print("Storm cannot export a scheduler here (zero-reward loops in the model); "
              "constructing an optimal strategy from Storm's values instead.")
        fallback_choice, V, succ, rew, inf_states = construct_total_reward_strategy(
            model, result, args.reward, args.tol)
        # Sanity check: the constructed strategy must achieve Storm's values.
        achieved = evaluate_strategy(model.nr_states, fallback_choice, succ, rew, inf_states)
        worst = max((abs(achieved[st] - V[st]) / max(1.0, abs(V[st]))
                     for st in range(model.nr_states) if st not in inf_states), default=0.0)
        print(f"Strategy check: max relative gap to optimal value = {worst:.2e}")
        if worst > 1e-3:
            print("warning: the constructed strategy does not reach the optimal value everywhere; "
                  "try a smaller --tol.", file=sys.stderr)
        if inf_states:
            print(f"note: {len(inf_states)} states have infinite optimal reward "
                  "(the poacher can collect reward forever).", file=sys.stderr)
    else:
        print("error: storm produced no scheduler for this property "
              "(e.g. step-bounded properties do not support scheduler extraction).", file=sys.stderr)
        return 1

    # ---- Collect policy ---------------------------------------------------
    choice_labeling = model.choice_labeling if _has(model, "choice_labeling") else None
    choice_origins = model.choice_origins if _has(model, "choice_origins") else None
    valuations = model.state_valuations if _has(model, "state_valuations") else None

    def action_name(state, local_choice):
        global_idx = model.get_choice_index(state, local_choice)
        if choice_labeling is not None:
            labels = choice_labeling.get_labels_of_choice(global_idx)
            if labels:
                return ",".join(sorted(labels))
        if choice_origins is not None:
            info = choice_origins.get_choice_info(global_idx)
            if info and info != "No origin":
                return info
            if info == "No origin":
                # Storm made this state absorbing (e.g. target already reached).
                return "-"
        return f"choice_{local_choice}"

    policy = []
    policy_rows = {}
    for state in model.states:
        sid = state.id
        val = state_valuation(valuations, sid)
        if fallback_choice is not None:
            row = fallback_choice[sid]
            acts = {action_name(sid, row - model.transition_matrix.get_row_group_start(sid)): 1.0}
            policy_rows[sid] = {row: 1.0}
            choice = None
        else:
            choice = scheduler.get_choice(sid)
        if choice is None:
            pass
        elif choice.deterministic:
            local = choice.get_deterministic_choice()
            acts = {action_name(sid, local): 1.0}
            policy_rows[sid] = {model.get_choice_index(sid, local): 1.0}
        else:
            dist = choice.get_choice_as_distribution() if hasattr(choice, "get_choice_as_distribution") \
                else choice.get_choice()
            acts = {action_name(sid, c): float(p) for c, p in dist}
            policy_rows[sid] = {model.get_choice_index(sid, c): float(p) for c, p in dist}
        value = float(value_at(result, sid))
        policy.append({
            "state": sid,
            "initial": sid == init,
            "valuation": val,
            "action": acts,
            "value": value if math.isfinite(value) else str(value),
            "labels": sorted(state.labels),
        })

    # ---- Write output ------------------------------------------------------
    with open(args.output, "w") as f:
        if args.json:
            json.dump({"model": args.model, "property": prop_str, "policy": policy}, f, indent=2)
        else:
            f.write(f"# model: {args.model}\n# property: {prop_str}\n")
            f.write(f"# optimal value (initial state): {value_at(result, init)}\n")
            f.write("# state | valuation | action | expected reward   (* = initial state, '-' = target reached, no decision needed)\n")
            for e in policy:
                vstr = ", ".join(f"{k}={v}" for k, v in e["valuation"].items())
                if len(e["action"]) == 1:
                    astr = next(iter(e["action"]))
                else:
                    astr = " | ".join(f"{a}:{p:.4g}" for a, p in e["action"].items())
                mark = "*" if e["initial"] else " "
                f.write(f"{mark}{e['state']} | {vstr} | {astr} | {e['value']}\n")

    print(f"Wrote strategy for {len(policy)} states to {args.output}")

    # ---- Probability of reaching the --reach states within --steps steps ---
    if reach_expr is not None:
        label = reach_expr.strip('"') if reach_is_label else REACH_LABEL
        goal = {st for st in range(model.nr_states) if label in model.labeling.get_labels_of_state(st)}
        bounded = f'F<={args.steps} "{label}"'
        print(f"\nReachability of {reach_expr} within {args.steps} steps "
              f"({len(goal)} of {model.nr_states} states satisfy it):")
        probs = bounded_reach_under_policy(model, policy_rows, goal, args.steps)
        p_init = probs[init]
        print(f"  under the synthesized policy:  P = {p_init:.6f}")
        # Context: best and worst case over all poacher strategies.
        for opt in ("max", "min"):
            prop = parse_properties(f"P{opt}=? [{bounded}]", program)[0]
            res = stormpy.model_checking(model, prop)
            print(f"  P{opt} over all strategies:     P = {float(value_at(res, init)):.6f}")
        if args.target:
            print("  note: with --target, Storm makes target states absorbing in the built model, "
                  "so the poacher stops moving once the target is reached.")

        if args.json:
            with open(args.output) as f:
                data = json.load(f)
            data["reachability"] = {"expression": reach_expr, "steps": args.steps,
                                    "probability_initial": p_init}
            for e in data["policy"]:
                e["reach_probability"] = probs[e["state"]]
            with open(args.output, "w") as f:
                json.dump(data, f, indent=2)
        else:
            with open(args.output, "a") as f:
                f.write(f"# P(F<={args.steps} {reach_expr}) under this policy "
                        f"from the initial state: {p_init}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
