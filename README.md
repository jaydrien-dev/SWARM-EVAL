# Checked-execution swarm

An experiment in building a swarm of cheap LLMs that can both gather information and act on it (tool calls) without handing off to a stronger model. Domain-free by design: no task-specific prompts.

## How it works
- **Planner to code executor:** models write a JSON plan (tool / map / expr steps); a whitelisted Python evaluator runs it. Write tools are dry-run into intents and performed once, after commit.
- **Independent sources:** K plans plus J judge agents (LLM with read tools) each propose a canonical action set.
- **Commit rule:** act only when a plan and a judge agree, or all judges agree; otherwise hold the item and say so. Per-action fallback commits only actions that outnumber every rival.
- **Ordered mode:** dependent items are handled sequentially with earlier actions in context.
- **Verified replies:** the final text is composed from verified facts and gated by code on ids and numbers.
- **chain.py:** model writes state/violation-check code once; code carries the state step by step.

## Results (all measured on synthetic tool-use tasks with known ground truth; small n, see caveats)
| Test | Result |
|---|---|
| Plan audit on vs off (n=20) | 15/20 vs 13/20 exact, 0 wrong committed both; audit kept |
| Judge mix deepseek,gemma,deepseek vs ling31f,deepseek,gemma (n=20) | 15/20 vs 18/20, 41% faster |
| Shared reads between sources (n=24, 2 seeds) | -52% tool calls but fewer commits and one wrong commit; rejected |
| Parallel item groups (hard ordered, n=8) | 40% faster but wrong actions 1 to 3; rejected |
| Hard ordered tasks, swarm vs lone agents (n=8) | swarm 7/8; lone ling-3.1-flash 8/8 at about 10x lower cost; gpt-6.1-terra 8/8 |
| Swarm with the stronger model as base | no better than the lone model, 15-30x costlier |

## Honest takeaways
- On small, structured tasks a good cheap single agent matches the swarm; the swarm's earlier edge came from weak base models.
- The measured value is safety: the swarm held uncertain actions instead of committing wrong ones.
- The thesis still to test: a swarm that perceives at scale (many noisy, conflicting sources) and acts on it, vs gather-then-handoff to one strong model.
- Methodology: preregistered arms, Wilson intervals, fresh seeds, disk-cached calls, hard dollar caps.

## Running
Set `OPENROUTER_API_KEY` in the environment (never commit it). Tests: `python test_swarm.py`. Benchmarks: `python bench_domain4.py 20 mytag 9905 swarm`.
