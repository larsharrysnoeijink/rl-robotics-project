# Part 5: our own experiment, `ent0`

**Change:** PPO with `ent_coef=0.0` instead of the default `0.01`. Seeds 80 and 81, 500 000 steps, the same budget as the base runs.

```
python train.py --algo PPO --seed 80 --steps 500000 --eval-every 25000 --variation ent0 --set ent_coef=0.0
python train.py --algo PPO --seed 81 --steps 500000 --eval-every 25000 --variation ent0 --set ent_coef=0.0
```

**Brief's question:** does exploration explain the seeds that stop part-way?

## Prediction

The entropy bonus rewards the policy for keeping the spread σ of its Gaussian wide, so that it keeps trying varied torques; it adds no noise itself. With `ent_coef = 0` that reward is gone, so we expect σ to shrink faster and to end smaller than in the base run on the same seed. Exploration does not stop, because σ stays positive, but it narrows sooner. We therefore expect the policy to settle earlier on the first behaviour that works reasonably well: learning is slower, the final return is lower than in the base runs, and seeds are more likely to stop part-way, at the 0.278 m plateau where 7 of the 10 course reference seeds end.

## History of this prediction

- **Draft, 1 December 2026, written before the runs started**, in our own words: "The entropy coefficient will randomize more steps, as you use Gaussian noise to guide yourself! So making it zero reduces the exploration to 0, or maybe it is extending the time for it to find an optimum."
- **Refined, 1 December 2026, while the runs were in progress** (about 300 000 of 500 000 steps), without using their results. Two corrections from theory: the entropy term adds no noise, since the noise is the learned σ; and `ent_coef = 0` does not reduce exploration to zero, since σ stays positive. The direction of the prediction, less exploration and a slower route to the optimum, is the one in the draft.
