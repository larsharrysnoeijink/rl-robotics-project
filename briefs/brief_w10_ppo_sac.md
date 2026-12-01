# Homework 2 (Milestone 2): PPO and SAC

**Handed out:** Week 10 practical. **Closed:** Week 11 practical, where its quiz counts for 5% of your final grade.

**What you will see.** Two actor-critics on the project arm, one on-policy and one off-policy, against the LQR controller that fails from the start state. You compare them on environment steps and on wall-clock time, because the ranking can change between the two.

**Theory you need:** the Week 10 deck, in particular the frames on GAE, on PPO, and on deterministic actors, replay and entropy.

**Seeds.** As before: `10g`, `10g+1` and `10g+2`, with `g` your group number. Write `S` for a seed in the commands below.

**Time.** Start early, because this one needs computing time. On a recent laptop, one PPO run took about 6 minutes and one SAC run about 30 minutes, and they can run side by side if your laptop has the cores. Plan an evening or a night of unattended computing. Your own work on parts 1, 5 and 6 is about two hours.

**What to expect.** Your runs may not reach the target. On our reference runs PPO reached it on 3 of 10 seeds and SAC on 3 of 6 at these budgets, and the others stopped part-way. That is a result to report and explain, and it costs you no marks.

## 1. Complete the code

Open `models/ppo.py` and complete the two sections marked `YOUR CODE HERE`: the GAE recursion and the clipped objective. `models/sac.py` ships complete, since the deck gives its objective and leaves its internals aside. Check your work:

```
python -m unittest tests.test_c2_ppo
```

## 2. PPO

For each of your three seeds. The first seed also saves its data, which you need for later milestones:

```
python train.py --algo PPO --seed S --steps 500000 --eval-every 25000 --save-data
python train.py --algo PPO --seed S --steps 500000 --eval-every 25000
python train.py --algo PPO --seed S --steps 500000 --eval-every 25000
```

## 3. SAC

For your first two seeds:

```
python train.py --algo SAC --seed S --steps 200000 --eval-every 10000
```

## 4. Compare, and run your variation

```
python train.py --algo LQR
python compare.py --env PlanarArm-v0
python compare.py --env PlanarArm-v0 --x wall
python watch.py --algo LQR --path
python watch.py --algo SAC --run runs/PlanarArm-v0_SAC_base_seedS --path
```

Then your group's variation. Run a PPO variation on your first two seeds, and a SAC variation on your first seed. Group numbers above 7 start again from variation 1.

| Group | Algorithm | Name | Settings |
|-------|-----------|------|----------|
| 1 | PPO | `lam0` | `gae_lambda=0.0` |
| 2 | PPO | `lam1` | `gae_lambda=1.0` |
| 3 | PPO | `clip05` | `clip_eps=0.05` |
| 4 | PPO | `clip50` | `clip_eps=0.5` |
| 5 | SAC | `single` | `twin_critics=False` |
| 6 | SAC | `etasmall` | `tune_eta=False init_eta=0.01` |
| 7 | SAC | `etalarge` | `tune_eta=False init_eta=0.5` |

```
python train.py --algo ALGORITHM --seed S --steps BUDGET --eval-every 25000 --variation NAME --set SETTINGS
```

Use the same budget as in parts 2 and 3: 500000 for PPO, 200000 for SAC.

**If your training fails** and you cannot find out why, keep the run and show it at the oral check. Reference checkpoints and a logged dataset are released in the Week 11 session, so nobody is blocked from Milestone 3. If you need them earlier, show the instructor your failed run.

## 5. Your own experiment

Choose one setting to change, and test what you expect it to do. Bring these four lines to the oral check:

1. **Change:** one setting, different from your assigned variation.
2. **Prediction:** written before you run it, with the reason from the theory.
3. **Result:** your plot, on at least 2 seeds.
4. **Explanation:** why the prediction held or failed.

A wrong prediction that you can explain scores as well as a right one. Pick from the list below or propose your own, as long as it rests on theory already shown in class.

| Algorithm | Setting | Question |
|-----------|---------|----------|
| PPO | `n_epochs=1` or `n_epochs=40` | What does reusing a batch buy? |
| PPO | `n_steps=512` or `n_steps=8192` | Are frequent small batches better than rare large ones? |
| PPO | `ent_coef=0.0` | Does exploration explain the seeds that stop part-way? |
| PPO | `reward_scale=1.0` | Does the scale of the critic's targets matter to the actor? |
| SAC | `start_steps=10000` | What do the random steps at the start buy? |
| SAC | `buffer_size=5000` | What does a long memory buy? |
| SAC | `batch_size=32` | How much data does each update need? |

Two seeds of SAC take about an hour, so a PPO experiment leaves you more margin. Give your experiment a name of your own, with no underscore:

```
python train.py --algo PPO --seed S --steps 500000 --eval-every 25000 --variation NAME --set n_epochs=1
```

## 6. Prepare the pre-session questions

Be ready to answer these at the start of the session, with your own run on screen. Any member of the group may be asked. They are discussed orally and not marked, and the milestone rubric explains how the session is graded.

1. Show PPO and SAC against environment steps. Which was ahead at the end of your budget?
2. What wall-clock time did each take on your laptop?
3. Open your GAE loop. What does it reduce to at $\lambda = 0$ and at $\lambda = 1$?
4. Open your clip. What does it do to a ratio of 1.5 with a positive advantage?
5. Show the LQR path on the arm. Where does it go wrong?
6. What did your assigned variation change?
7. What was your own experiment: your prediction, your result, and why they agree or differ?

## 7. Upload

The day before the session, zip your `runs/` folder and upload it to the course page under your group's name. Leave out `dataset.npz`, which is large, and keep it on your laptop.
