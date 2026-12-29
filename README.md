# Fidelity gates under randomness

**Status: work in progress (week 2 of 3).** Gates are built; the full sweep and write-up are next. The numbers below are preliminary.

## The question

World-model training methods like PROWL-2 use a *fidelity gate*: they compare one imagined rollout from the world model against the one real continuation that was recorded, and flag the start state if the two diverge. This treats any divergence as model error.

That assumption only holds when outcomes are deterministic. When the environment is genuinely random, a perfectly correct model can predict a different but equally valid outcome and still be flagged.

**H1:** as environment randomness increases, a single-reference gate raises more false alarms, and the states it keeps for training shift away from random situations.

This repo tests H1 in a small gridworld where the true distribution of outcomes is known exactly, so every gate decision can be scored as a false alarm or a real catch.

## Setup

- **Gridworld:** a 9×9 map with walls and a goal. A band of "ice" cells in the middle is the only route across. On ice, a move slips to a random direction with probability `p`; elsewhere the world is deterministic. `p` is swept over {0, 0.1, 0.3, 0.5}.
- **Oracle:** restores any start state and replays the recorded actions under 50 seeds, giving the true spread of outcomes.
- **Data:** an ε-greedy behaviour policy (ε = 0.3) produces 1,000 recorded windows per `p` and per seed (3 seeds). Each window holds a start state, 10 recorded actions, and the one real path that followed.
- **World models:** hand-built so that where each one is wrong is known exactly:
  - `correct`: same rules as the real world, so any alarm on it is a false alarm
  - `missing_wall`, `teleport`: structural errors
  - `overconfident`: ignores randomness (a calibration error)

  All models share random seeds with the real world (common random numbers), so a bug is the only source of difference.
- **Gates:**
  - *Single-reference gate* (PROWL-2-style): one imagined rollout vs the one recorded path, scored by Manhattan distance (`mean_step`, `final` or `any`).
  - *Oracle gate* (upper bound): the model's distribution of outcomes vs the true distribution, scored by per-step total variation distance. It needs a resettable simulator, so it shows what is possible in principle, not a practical method.

## Preliminary result

Share of windows flagged by the single-reference gate at its strictest setting (flag any divergence). Each value is the mean of 3 seeds × 1,000 windows; across seeds it varies by about ±2 percentage points.

| p | correct | missing_wall | teleport | overconfident |
|---|---|---|---|---|
| 0.0 | 0% | 13% | 26% | 0% |
| 0.1 | 49% | 54% | 62% | 31% |
| 0.3 | 81% | 82% | 85% | 68% |
| 0.5 | 91% | 91% | 92% | 85% |

- With no randomness, the gate works as intended: the correct model is never flagged.
- As randomness grows, the perfectly correct model is flagged more and more often, and buggy models become hard to tell apart from it.
- The overconfident model, which ignores randomness, is flagged *less* than the correct model.

A buggy model is only wrong on windows where its bug changes the outcome, so its flag rates here include windows where it is actually right. The sweep will separate these using the oracle and report catch rates and AUROC.

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | All experiment settings and the seed plan |
| `env.py` | The gridworld (the "real environment") |
| `oracle.py` | Multi-seed replays giving the true outcome distribution |
| `data.py` | Behaviour policy and recorded windows |
| `models.py` | World models: one correct, three with planted errors; TV distance |
| `gate.py` | Single-reference gate and oracle gate |
| `plots.py` | Figures (saved to `results/figures/`) |
| `demo.py` | Visual demo of slipping on the ice |
| `tests/` | Tests for every module |

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v          # run the tests
python demo.py     # see the gridworld in action
python data.py     # generate the datasets (written to datasets/)
python gate.py     # preview of the gates
python plots.py    # generate the figures (written to results/figures/)
```

Everything is seeded, so results are identical on any machine.

## Roadmap

- [x] Gridworld with tunable randomness, plus tests
- [x] Oracle (exact replay of the true outcome distribution)
- [x] Behaviour policy and recorded data
- [x] World models: one correct, plus planted errors (structural and calibration)
- [x] Single-reference gate (PROWL-2-style) and an oracle gate as the upper bound
- [x] First figures: the setup, outcome spread vs `p`, flag rates vs `p`
- [ ] Sweep over `p`, thresholds and seeds: false-alarm rate, catch rate, AUROC, practice shift
- [ ] Remaining figures, write-up and limitations

## Known limitations (so far)

- A toy gridworld, not pixels or a learned neural world model.
- PROWL-2 does not publish its discrepancy metric or threshold, so the gate here is an approximation. The sweep reports AUROC so conclusions do not depend on one threshold.
- The oracle uses 50 replays per window, so rare outcomes can be missed.
- States very close to the goal are under-sampled, because windows need 10 recorded steps.
- PROWL-2's repair and readmission loop is not simulated.

## References

- Odyssey. *PROWL-2: Jointly learning simulation and decision-making*, 2026.
- Güzel et al. *PROWL-1*, arXiv 2605.18803, 2026.
- Jiang et al. *Grounding aleatoric uncertainty for unsupervised environment design*, NeurIPS 2022.
- Sadeghi et al. *CaliBench*, TMLR 2026.