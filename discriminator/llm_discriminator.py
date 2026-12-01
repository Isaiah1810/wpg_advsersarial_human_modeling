"""
LLM discriminator: can an LLM tell human poacher play apart from AI poacher play?

Each test shows the LLM two trajectories, one from a human and one from another source,
in the same text format and in random order, and asks which one is the human. If the
LLM is right about 50% of the time, the source looks human to it.

Everything is converted to the poacher state space of irl/wpg_adapter.py before it is
shown, so human games and AI games look the same apart from their behavior:
    state  = (distance to drone, sees drone, hiding, using jammer)
    action = approach, retreat, sidestep, stay, hide, shoot, jam

Conditions (the "other" side of each pair):
    human     other human games (sanity check: expect about 50%)
    uniform   a poacher choosing uniformly random actions (expect close to 100%)
    bc        behavior cloning fit on the human training games
    irl       the MaxEnt IRL policy fit on the human training games
    <name>    any folder of game runs given with --games NAME=DIR (scripted or PPO poachers)

The policy conditions are sampled in the MDP estimated from the human training games,
which is the same MDP that IRL is trained in.

Run from the repository root:
    python -m discriminator.llm_discriminator --human <dir> --conditions human uniform bc irl
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from irl.maxent_irl import sample_trajectories, maxent_irl
from irl.wpg_adapter import (
    ACTION_NAMES, N_ACTIONS, N_STATES, TERMINAL, Episode, bc_policy, build_demos,
    decode_state, estimate_mdp, load_episodes, make_features,
)

POLICY_CONDITIONS = ('uniform', 'bc', 'irl')


# --------------------------------------------------------------------------------------
# Trajectories as text
# --------------------------------------------------------------------------------------

@dataclass
class Traj:
    """
    One trajectory in the poacher state space.

    Attributes:
        states: state index per step, without TERMINAL padding.
        actions: action index per step; -1 if unknown.
        source: where it came from ('human', 'irl', 'b1', ...).
        ref: run directory or sample number, for tracing results back.
    """
    states: np.ndarray
    actions: np.ndarray
    source: str
    ref: str


def from_episode(ep: Episode, source: str) -> Traj:
    return Traj(ep.states, ep.actions, source, str(ep.run_dir))


def from_samples(states: np.ndarray, actions: np.ndarray, source: str, ref: str) -> Traj:
    """Cut a sampled trajectory at its first TERMINAL step, where the game ended."""
    end = np.flatnonzero(states == TERMINAL)
    n = int(end[0]) if len(end) else len(states)
    return Traj(states[:n], actions[:n].copy(), source, ref)


def crop(traj: Traj, n: int) -> Traj:
    """The first n steps of a trajectory."""
    return Traj(traj.states[:n], traj.actions[:n], traj.source, traj.ref)


def to_text(traj: Traj, show_end: bool = True) -> str:
    """
    One line per step. The action on the last step is never shown: games logged from
    the simulator cannot tell what the poacher did on its last step, so showing it only
    for sampled trajectories would give them away. With show_end=False the line saying
    how long the game lasted is left out, for cropped trajectories.
    """
    lines = []
    for t, (s, a) in enumerate(zip(traj.states, traj.actions)):
        st = decode_state(int(s))
        action = ACTION_NAMES[a] if (a >= 0 and t < len(traj.states) - 1) else '?'
        lines.append(f"t={t:<3d} dist={st.distance:<2d} sees_drone={'Y' if st.sees_drone else 'N'} "
                     f"hiding={'Y' if st.hiding else 'N'} jammer={'Y' if st.using_jammer else 'N'} "
                     f"-> {action}")
    if show_end:
        lines.append(f"(game over after {len(traj.states)} steps)")
    return '\n'.join(lines)


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert at telling human players apart from computer players.

The game: a poacher moves on a 20x20 grid map with trees, trying to avoid a surveillance \
drone that tries to find and photograph them. The poacher can move, hide under trees, \
shoot at the drone when it is close, and jam the drone's GPS.

Each trajectory lists the poacher's situation and action at every time step:
- dist: distance to the drone in grid cells (capped at 20)
- sees_drone: whether the poacher can currently see the drone (Y/N)
- hiding: whether the poacher is standing under trees (Y/N)
- jammer: whether the drone's GPS is being jammed (Y/N)
- action: approach / retreat / sidestep (move closer to, away from, or around the drone), \
stay, hide (move under trees), shoot, jam. '?' means unknown.

The steps were recorded once per game tick, so all trajectories have the same format."""

QUESTION = """\
Exactly one of the two trajectories above was played by a human. The other was played \
by a computer program. Which one was played by the human?

Think about what humans tend to do differently from programs, then answer with a JSON \
object only, on the last line, in this form:
{"reasoning": "<one or two sentences>", "human": "A" or "B", "confidence": <0.5 to 1.0>}"""


def build_prompt(a: Traj, b: Traj, examples: list[Traj], match_length: bool = False) -> str:
    """
    With match_length, both trajectories are cut to the length of the shorter one and
    the game-over line is left out, so the LLM cannot use game length or the ending.
    """
    if match_length:
        n = min(len(a.states), len(b.states))
        a, b = crop(a, n), crop(b, n)
    show_end = not match_length
    parts = []
    if examples:
        parts.append("Here are some example trajectories, all played by humans:")
        for i, ex in enumerate(examples, 1):
            parts.append(f"<example_{i}>\n{to_text(ex, show_end)}\n</example_{i}>")
        parts.append("Now the test:")
    parts.append(f"<trajectory_A>\n{to_text(a, show_end)}\n</trajectory_A>")
    parts.append(f"<trajectory_B>\n{to_text(b, show_end)}\n</trajectory_B>")
    parts.append(QUESTION)
    return '\n\n'.join(parts)


def parse_answer(text: str) -> dict:
    """Read the last JSON object in the reply; fall back to a bare A/B."""
    for match in reversed(list(re.finditer(r'\{[^{}]*\}', text, re.DOTALL))):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        human = str(obj.get('human', '')).strip().upper()
        if human in ('A', 'B'):
            return {'human': human, 'confidence': _to_float(obj.get('confidence')),
                    'reasoning': str(obj.get('reasoning', ''))}
    # Fallbacks that only accept an explicit answer, not a passing mention of "trajectory A"
    found = re.findall(r'"human"\s*:\s*"([AB])"', text, re.IGNORECASE)
    if not found:
        last_line = text.strip().splitlines()[-1].strip(' .*"\'') if text.strip() else ''
        found = [last_line.upper()] if last_line.upper() in ('A', 'B') else []
    return {'human': found[-1].upper() if found else None, 'confidence': None, 'reasoning': text[-300:]}


def _to_float(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------------------

class Backend:
    name = 'base'

    def ask(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class AnthropicBackend(Backend):
    """Needs ANTHROPIC_API_KEY."""
    name = 'anthropic'

    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def ask(self, system: str, prompt: str) -> str:
        # No temperature argument: newer versions of the anthropic library do not accept it
        reply = self.client.messages.create(
            model=self.model, max_tokens=4000, system=system,
            messages=[{'role': 'user', 'content': prompt}],
        )
        text = ''.join(block.text for block in reply.content if getattr(block, 'type', '') == 'text')
        if not text.strip():
            # Record why the reply is empty (e.g. the token budget ran out during reasoning)
            kinds = [getattr(block, 'type', '?') for block in reply.content]
            text = f"[empty reply: stop_reason={getattr(reply, 'stop_reason', None)}, blocks={kinds}]"
        return text


class OpenAIBackend(Backend):
    """Needs OPENAI_API_KEY."""
    name = 'openai'

    def __init__(self, model: str):
        import openai
        self.client = openai.OpenAI()
        self.model = model

    def ask(self, system: str, prompt: str) -> str:
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
        try:
            reply = self.client.chat.completions.create(model=self.model, temperature=0.0, messages=messages)
        except Exception as err:
            # Reasoning models only accept the default temperature
            if 'temperature' not in str(err):
                raise
            reply = self.client.chat.completions.create(model=self.model, messages=messages)
        return reply.choices[0].message.content or ''


class RandomBackend(Backend):
    """Guesses at random. For testing the pipeline without an API key; expect about 50%."""
    name = 'random'

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def ask(self, system: str, prompt: str) -> str:
        return json.dumps({'reasoning': 'random guess', 'human': self.rng.choice('AB'), 'confidence': 0.5})


def make_backend(name: str, model: str | None) -> Backend:
    if name == 'anthropic':
        return AnthropicBackend(model or 'claude-sonnet-5-5')
    if name == 'openai':
        return OpenAIBackend(model or 'gpt-5')
    if name == 'random':
        return RandomBackend()
    raise ValueError(f"unknown backend {name}")


# Errors that will not go away by retrying (wrong key, wrong model name, bad request)
_NO_RETRY = ('AuthenticationError', 'PermissionDeniedError', 'NotFoundError', 'BadRequestError')


def ask_with_retries(backend: Backend, system: str, prompt: str, tries: int = 4) -> str:
    for attempt in range(tries):
        try:
            return backend.ask(system, prompt)
        except Exception as err:  # rate limits, timeouts, server errors
            if attempt == tries - 1 or type(err).__name__ in _NO_RETRY:
                raise
            wait = 2 ** attempt * 5
            print(f"  LLM call failed ({type(err).__name__}: {err}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------

def fit_policies(train: list[Episode], horizon: int, iters: int, l2: float, alpha: float) -> tuple:
    """Estimate the MDP from the human training games and fit BC and IRL on them."""
    mdp = estimate_mdp(train, alpha=alpha)
    policies = {
        'uniform': np.full((horizon, N_STATES, N_ACTIONS), 1.0 / N_ACTIONS),
        'bc': bc_policy(train, horizon, alpha),
    }
    result = maxent_irl(mdp, make_features(), build_demos(train, horizon), horizon,
                        n_iters=iters, lr=0.05, l2=l2)
    policies['irl'] = result.policy
    return mdp, policies, result


def sample_source(mdp, policy: np.ndarray, name: str, n: int, rng: np.random.Generator) -> list[Traj]:
    samples = sample_trajectories(mdp, policy, n, rng)
    return [from_samples(d.states, d.actions, name, f"{name}#{i}") for i, d in enumerate(samples)]


# --------------------------------------------------------------------------------------
# Pairs and scoring
# --------------------------------------------------------------------------------------

@dataclass
class Pair:
    pair_id: str
    condition: str
    human_slot: str     # 'A' or 'B'
    a: Traj
    b: Traj


def make_pairs(condition: str, humans: list[Traj], others: list[Traj], n: int,
               rng: random.Random) -> list[Pair]:
    """
    n pairs of (human, other), each in random order. Trajectories are reused only once
    every one has been used.
    """
    def cycle(items):
        while True:
            order = items[:]
            rng.shuffle(order)
            yield from order

    hs, os_ = cycle(humans), cycle(others)
    pairs = []
    for i in range(n):
        h, o = next(hs), next(os_)
        human_slot = rng.choice('AB')
        a, b = (h, o) if human_slot == 'A' else (o, h)
        pairs.append(Pair(f"{condition}-{i:03d}", condition, human_slot, a, b))
    return pairs


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n."""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def binomial_p_value(k: int, n: int) -> float:
    """Two-sided exact test of accuracy = 0.5."""
    if n == 0:
        return float('nan')
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[k] * (1 + 1e-9)))


def summarize(records: list[dict]) -> list[dict]:
    rows = []
    for condition in dict.fromkeys(r['condition'] for r in records):
        rs = [r for r in records if r['condition'] == condition]
        answered = [r for r in rs if r['answer'] in ('A', 'B')]
        k = sum(r['correct'] for r in answered)
        n = len(answered)
        lo, hi = wilson_interval(k, n)
        rows.append({
            'condition': condition, 'pairs': len(rs), 'answered': n, 'correct': k,
            'accuracy': round(k / n, 3) if n else float('nan'),
            'ci95_low': round(lo, 3), 'ci95_high': round(hi, 3),
            'p_value_vs_50': round(binomial_p_value(k, n), 4),
            'picked_A': round(np.mean([r['answer'] == 'A' for r in answered]), 3) if n else float('nan'),
        })
    return rows


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Ask an LLM to tell human poacher games from AI ones.")
    p.add_argument('--human', nargs='+', type=Path, required=True,
                   help="directories containing human game runs")
    p.add_argument('--games', nargs='*', default=[], metavar='NAME=DIR',
                   help="extra sources from game runs, e.g. scripted=data/b2 ppo=data/ppo")
    p.add_argument('--conditions', nargs='+', default=['human', 'uniform', 'bc', 'irl'],
                   help="which conditions to run: human, uniform, bc, irl, and names from --games")
    p.add_argument('--pairs', type=int, default=40, help="pairs per condition")
    p.add_argument('--shots', type=int, default=0, help="labeled human examples shown in each prompt")
    p.add_argument('--train-frac', type=float, default=0.5,
                   help="fraction of human games used to fit BC/IRL and for examples; the rest are tested")
    p.add_argument('--backend', default='random', choices=['anthropic', 'openai', 'random'])
    p.add_argument('--model', default=None)
    p.add_argument('--workers', type=int, default=4, help="parallel LLM calls")
    p.add_argument('--horizon', type=int, default=101, help="sim.timeout + 1")
    p.add_argument('--iters', type=int, default=500, help="IRL iterations")
    p.add_argument('--l2', type=float, default=0.01)
    p.add_argument('--alpha', type=float, default=1.0, help="smoothing for T and BC")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=Path('results/llm_discriminator'))
    p.add_argument('--match-length', action='store_true',
                   help="cut both trajectories in a pair to the shorter one's length and hide the game length")
    p.add_argument('--dry-run', action='store_true', help="write the prompts without calling the LLM")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rng_np = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)

    # Human games: train part fits BC/IRL and supplies examples, test part goes into pairs
    human_eps = load_episodes(args.human)
    if len(human_eps) < 4:
        raise SystemExit(f"need at least 4 human games, found {len(human_eps)} under {args.human}")
    order = rng_np.permutation(len(human_eps))
    n_train = max(2, int(len(human_eps) * args.train_frac))
    train = [human_eps[i] for i in order[:n_train]]
    test = [from_episode(human_eps[i], 'human') for i in order[n_train:]]
    examples = [from_episode(train[i], 'human') for i in range(min(args.shots, len(train)))]
    print(f"human games: {len(human_eps)} ({len(train)} train, {len(test)} test)")

    # Other sources
    extra = dict(item.split('=', 1) for item in args.games)
    sources: dict[str, list[Traj]] = {}
    if any(c in POLICY_CONDITIONS for c in args.conditions):
        print("fitting BC and IRL on the human training games ...")
        mdp, policies, irl_result = fit_policies(train, args.horizon, args.iters, args.l2, args.alpha)
        print(f"IRL: {len(irl_result.history)} iterations, final |grad| "
              f"{irl_result.history[-1]['grad_norm']:.4f}, theta {np.round(irl_result.theta, 3)}")
        for name in POLICY_CONDITIONS:
            if name in args.conditions:
                sources[name] = sample_source(mdp, policies[name], name, max(args.pairs, 50), rng_np)
    for name, directory in extra.items():
        eps = load_episodes([Path(directory)])
        if not eps:
            raise SystemExit(f"no game runs found under {directory}")
        sources[name] = [from_episode(ep, name) for ep in eps]

    # Pairs
    pairs = []
    for condition in args.conditions:
        if condition == 'human':
            # Two disjoint halves of the test games, so a game is never paired with itself
            half = len(test) // 2
            ps = make_pairs('human', test[:half], test[half:], args.pairs, rng)
        elif condition in sources:
            ps = make_pairs(condition, test, sources[condition], args.pairs, rng)
        else:
            raise SystemExit(f"unknown condition {condition}; give it with --games {condition}=DIR")
        pairs.extend(ps)
    for condition in args.conditions:
        lengths = [len(t.states) for p in pairs if p.condition == condition
                   for t in (p.a, p.b) if t.source != 'human' or condition == 'human']
        print(f"  {condition:<10} {sum(p.condition == condition for p in pairs)} pairs, "
              f"mean length {np.mean(lengths):.1f} steps (human test games: "
              f"{np.mean([len(t.states) for t in test]):.1f})")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / 'config.json', 'w') as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)
    if args.dry_run:
        with open(args.out / 'prompts.jsonl', 'w') as f:
            for p in pairs:
                f.write(json.dumps({'pair_id': p.pair_id, 'condition': p.condition,
                                    'human_slot': p.human_slot, 'system': SYSTEM_PROMPT,
                                    'prompt': build_prompt(p.a, p.b, examples, args.match_length)}) + '\n')
        print(f"dry run: wrote {len(pairs)} prompts to {args.out / 'prompts.jsonl'}")
        return

    # Ask the LLM; results are appended as they come in, and pairs already answered are skipped
    results_path = args.out / 'results.jsonl'
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec['pair_id']] = rec
    todo = [p for p in pairs if p.pair_id not in done]
    print(f"asking {args.backend} about {len(todo)} pairs ({len(done)} already done) ...")
    backend = make_backend(args.backend, args.model)

    def run(pair: Pair) -> dict:
        prompt = build_prompt(pair.a, pair.b, examples, args.match_length)
        reply = ask_with_retries(backend, SYSTEM_PROMPT, prompt)
        ans = parse_answer(reply)
        if ans['human'] is None:
            # Ask once more if the reply could not be read (cut off or empty)
            reply = ask_with_retries(backend, SYSTEM_PROMPT, prompt)
            ans = parse_answer(reply)
        return {
            'pair_id': pair.pair_id, 'condition': pair.condition, 'human_slot': pair.human_slot,
            'answer': ans['human'], 'correct': ans['human'] == pair.human_slot,
            'confidence': ans['confidence'], 'reasoning': ans['reasoning'],
            'a_source': pair.a.source, 'a_ref': pair.a.ref, 'a_len': len(pair.a.states),
            'b_source': pair.b.source, 'b_ref': pair.b.ref, 'b_len': len(pair.b.states),
            'shown_len': min(len(pair.a.states), len(pair.b.states)) if args.match_length else None,
            'backend': backend.name, 'model': getattr(backend, 'model', None), 'raw': reply,
        }

    with open(results_path, 'a') as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, rec in enumerate(pool.map(run, todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            done[rec['pair_id']] = rec
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")

    records = [done[p.pair_id] for p in pairs]
    rows = summarize(records)
    with open(args.out / 'summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'condition':<12}{'accuracy':>9}{'95% CI':>16}{'p vs 50%':>10}{'n':>5}")
    for r in rows:
        print(f"{r['condition']:<12}{r['accuracy']:>9.2f}   [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]"
              f"{r['p_value_vs_50']:>10.3f}{r['answered']:>5}")
    print("\naccuracy = how often the LLM picked the human; 0.5 means it cannot tell them apart")
    print(f"results: {results_path}, summary: {args.out / 'summary.csv'}")


if __name__ == '__main__':
    main()
