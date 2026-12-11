# LLM Discriminator
Tests whether an LLM can tell human poacher games apart from AI poacher games. Each test
shows the LLM two trajectories, one human and one from another source, in random order,
and asks which one is the human. Accuracy near 50% means the LLM cannot tell them apart.

## How It Works
1. Human games are split in two. The **train** half is used to estimate the MDP and fit
   BC and IRL (with `irl/wpg_adapter.py`), and for few-shot examples. The **test** half
   goes into the pairs, so a policy is never compared against the games it learned from.
2. Every trajectory is converted to the poacher state space of `irl/wpg_adapter.py` and
   written as text, one line per step:
   ```
   t=4   dist=17 sees_drone=N hiding=N jammer=N -> sidestep
   ```
   Human and AI trajectories go through the same code, so only their behavior differs.
   The last step's action is always shown as `?`, because game logs cannot tell what the
   poacher did on its last step.
3. For each condition, the script builds `--pairs` pairs (human vs other), asks the LLM,
   and reports accuracy with a 95% confidence interval and a test against 50%.

## Conditions
| Condition | Other side of the pair | Expected | Purpose |
|---|---|---|---|
| `human` | other human test games | ~50% | Sanity check: well above 50% means the setup is biased |
| `uniform` | random actions | ~100% | Shows the LLM can read the format |
| `bc` | behavior cloning | between | Simple imitation baseline |
| `irl` | MaxEnt IRL policy | hopefully ~50% | The main result |
| `<name>` | game runs from `--games <name>=<dir>` | | Scripted poachers, or a PPO poacher later |

`uniform`, `bc` and `irl` are sampled in the MDP estimated from the human train games.
Sources given with `--games` are real games from the simulator.

## Running
From the repository root, with the virtual environment active:

```shell
# check the prompts without calling an LLM
python -m discriminator.llm_discriminator --human data/human --dry-run

# real run (needs ANTHROPIC_API_KEY, or OPENAI_API_KEY with --backend openai)
python -m discriminator.llm_discriminator --human data/human \
    --conditions human uniform bc irl --pairs 50 --backend anthropic --out results/zero_shot

# few-shot: show 3 labeled human games in each prompt
python -m discriminator.llm_discriminator --human data/human --shots 3 \
    --backend anthropic --out results/three_shot

# compare against other game runs too (e.g. scripted poachers, or a PPO poacher later)
python -m discriminator.llm_discriminator --human data/human \
    --games scripted=data/b2 --conditions human irl scripted --backend anthropic
```

`--backend random` guesses at random (about 50% everywhere) and is useful for testing
without an API key.

Main options: `--pairs` (per condition, default 40), `--shots` (default 0),
`--train-frac` (default 0.5), `--model`, `--workers` (parallel calls, default 4),
`--seed` (same seed gives the same pairs), and the IRL options `--iters`, `--l2`,
`--alpha`, `--horizon`.

## Output
In `--out`:
- `summary.csv`: per condition, accuracy, 95% CI, p-value against 50%, and how often
  the LLM answered A (should be about 0.5; far from it means a position bias).
- `results.jsonl`: one line per pair with the answer, whether it was correct, the LLM's
  reasoning, and the sources and lengths of both trajectories. Rerunning with the same
  `--out` skips the pairs already answered, so an interrupted run can be resumed.
- `config.json`: the arguments used.
- `prompts.jsonl` (only with `--dry-run`): the exact prompts.

## Caveats
- **Game length is visible.** The script prints the mean length of each source. If a
  source's games are much shorter or longer than the human ones, the LLM can use that
  alone. This is real behavior, but report it next to the accuracy.
- **The estimated MDP ends games early for unusual behavior.** States that humans never
  visited lead straight to game over, and actions never or rarely taken (shoot, jam,
  hide) get an inflated chance of ending the game, because the unknown last action of
  each game is spread over all actions. So `uniform` games last only a few steps. This
  comes from `estimate_mdp` in `irl/wpg_adapter.py` and goes away with a better MDP.
- **Sample size.** With 40 pairs, the 95% CI is about ±15 percentage points. Use the
  same `--seed` across runs so different models or shot counts see the same pairs.
