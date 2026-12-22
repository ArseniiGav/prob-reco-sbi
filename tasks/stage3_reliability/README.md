# Tasks: Reliability of the posteriors

In stage 2b your network gave every event a posterior: not only "the energy is 2.3 MeV", but "2.3 ± 0.1 MeV". Can
you believe the ± 0.1? For simple events you compared the network with the exact posterior. For the full detector
there is no exact posterior. This stage shows how to check a posterior without one. All you need are simulated
events, because for them you know the truth.

<p align="center"><img src="../../docs/img/reliability/same_flash_again.gif" width="760" alt="Animation: the same flash of light is simulated forty times; two networks answer with a region every time; on the left the regions are as large as the scatter of the answers and mostly hold the true vertex, on the right they are tiny and miss it"></p>

*The same flash, simulated again and again. The left network is reliable: the error that it claims is the real scatter
of its answers. The right one is much too sure of itself.*

- **Core tasks:** R1 to R3 (about 4.5 hours). **Bonus:** RB.
- **One week, one meeting.** For every section, be ready to explain its figure in your own words and to answer its
  "why" question (both are named under the section title).
- The question IDs (R1.1, R2.3, ...) are fixed: we go through the answers by ID together.
- **Levels**, as in 2b. *easy*: a few lines of code and one figure; the work is the interpretation. *medium*: a short
  piece of your own code, with a skeleton in the hints.
- Background: [docs/reliability.md](../../docs/reliability.md) explains every check with an animation, and
  [notebooks/03_reliability.ipynb](../../notebooks/03_reliability.ipynb) is a guided first look.
- **Almost no training.** You reuse your network of N3.1. R2 trains two networks, one to two minutes each.

## Set-up and data

Update your clone with `git pull`, then check the new functions with their tests:

```bash
python -m pytest tests/test_reliability.py       # ends with "... passed"
```

| file | what | used in |
|---|---|---|
| `data/n3_chain_default.pt` | your network of N3.1 | R1 to R3 |
| `data/n3_full_test.h5` | 5000 test events, never used for training | R1 to R3 |
| `data/n3_full_train.h5` | the training events | R2 |
| `data/r3_less_light.h5` | 5000 events of a detector with 10 % less light (new) | R3.4 |

You have the first three from 2b. If something is missing, `python examples/make_npe_data.py` makes the events again,
and N3.1 the network. The new file takes a few seconds:

```bash
flashsim generate --light-yield 900 -n 5000 --seed 31 -o data/r3_less_light.h5
```

Most tasks start with these lines:

```python
import matplotlib.pyplot as plt
import numpy as np

from prob_reco_sbi.npe import load_model, load_pairs

flow, history, info = load_model("data/n3_chain_default.pt")
theta, x = load_pairs("data/n3_full_test.h5", "charge+time")  # the true parameters [5000, 3], the observations
samples = flow.sample(x, 1000, seed=1).numpy()  # [1000, 5000, 3]: 1000 posterior samples of every event
theta = theta.numpy()
```

**What to hand in** is as in [2b](../stage2b_npe/README.md#what-to-hand-in): figures with the question ID in the file
name, a few sentences per question with the numbers you measured, and your code with its seeds.

## Words

| word | meaning |
|---|---|
| 68 % interval | the central 68 % of the posterior samples: 16 % of them lie below it and 16 % above |
| credible level $\alpha$ | the probability with which an interval claims to hold the truth, here 68 % |
| coverage | the fraction of the events whose interval holds the truth |
| calibrated, honest | the coverage equals the credible level, at every level |
| overconfident | the posteriors are too narrow: the ranks pile up at both ends, and the coverage is below the level |
| underconfident | the posteriors are too wide: the ranks pile up in the middle, and the coverage is above the level |
| biased | the posteriors are shifted: the ranks pile up at one end, and the coverage is below the level too |
| rank of the truth $u$ | the fraction of the posterior samples below the true value, between 0 and 1 |
| range of chance | a fraction $p$ measured on $N$ events scatters by $\sigma_p = \sqrt{p (1 - p) / N}$; the range is $p \pm 1.96 \sigma_p$ and holds 95 % of the measurements |
| predictive check | events are simulated with parameters drawn from the posterior and compared with the observed event |

All other symbols are those of [2b](../stage2b_npe/README.md#notation).

---

## R1 Does 68 % mean 68 %? (about 1.5 hours)

<p align="center"><img src="../../docs/img/reliability/coverage_counting.gif" width="760" alt="Animation: the 68 % intervals of 100 simulated events appear one by one, colored by whether they hold the true energy, and the fraction that holds it settles at 68 %"></p>

<p align="center"><img src="../../docs/img/reliability/rank_histogram.gif" width="760" alt="Animation: for one event after another, the posterior samples below the true energy are counted, and the event drops into the histogram of the ranks"></p>

**Goal:** find out whether your network is honest, using only events whose truth you know.

**Data:** your network of N3.1 and the 5000 test events.

**From the package:** `flow.sample`. Write the ranks and the coverage yourself, one line each; `posterior_ranks` and
`expected_coverage` are the package versions to compare with.

**At the meeting.** *Figure:* the rank histograms and the coverage curve of your network (R1.2, R1.3). *Why:* why is
the histogram of the ranks flat when the posterior is right?

**R1.1** *(easy)* One hundred intervals. For the test events 200 to 299, draw the 68 % interval of the energy minus
the true energy, one bar per event, and color the bars that miss the truth. How many hold it? Count in all 50 blocks of
100 events too: how much does the count scatter? Then count all 5000 events together. Is the result compatible with
68 %?

**R1.2** *(easy)* R1.1 tests one level, and it does not show on which side the truth is missed. The rank of the truth
shows both: for every event, the fraction of the samples below the true value, for $x_0$, $y_0$ and $E$. Draw the
histogram of the 5000 ranks in 20 bins with the range of chance. Is it flat?

**R1.3** *(easy)* The coverage curve: for the credible levels from 0 to 1, the fraction of the events whose central
interval holds the truth, for $x_0$, $y_0$ and $E$, with the diagonal. Read off the coverage at 68 % and at 95 %.

**R1.4** *(easy)* A posterior that knows nothing. Forget the network: take 1000 draws from the prior as the
"posterior" of every event. Make the figures of R1.2 and R1.3 for it, and compare the median width of the vertex
posterior with that of your network. What does a coverage check tell you, and what not?

**Deliverables:** the 100 intervals with the counts (R1.1); the rank histograms (R1.2); the coverage curve with the
values at 68 % and 95 % (R1.3); the same two figures for the prior, and both widths (R1.4).

**Hints**
- The first animation above shows R1.1 and the second one R1.2, both for events at the center of the detector with their
  exact posterior (N1).
- R1.1: `np.percentile(samples[..., 2], [16, 84], axis=0)` returns both ends of the interval for every event.
- R1.1: `hit.reshape(50, 100).sum(axis=1)` counts in the 50 blocks, with `hit` true where the interval holds the truth.
  Compare the standard deviation of the 50 counts with $\sigma_p$. The range of chance is about ± 9 events for 100
  events and about ± 1.3 % for 5000.
- R1.2: `(samples < theta).mean(axis=0)` has the shape `[5000, 3]`. In a flat histogram every bin holds the fraction
  $p = 1/20$ of the events, that is 250. The range of chance is 250 ± 30, and one bin of 20 outside it is normal: this
  is what 95 % means.
- R1.3: the central interval of level $\alpha$ holds the truth when the rank lies between $(1 - \alpha)/2$ and
  $(1 + \alpha)/2$, that is when $\lvert 2u - 1 \rvert \le \alpha$. The value at 68 % can differ from R1.1 by about
  0.2 %, because `np.percentile` interpolates between the samples.
- R1.3: on the diagonal you cannot see a deviation of 1 %. Draw the coverage minus the level in a second panel, with
  the range of chance. No trained network is perfect: a deviation of a few percent is a result, not a bug.
- R1.4: draws from the prior in the shape of the samples:
  ```python
  from prob_reco_sbi.flash import sample_prior

  prior = sample_prior(1000 * 5000, rng=1)
  prior = np.stack([prior["x"], prior["y"], prior["energy"]], axis=-1).reshape(1000, 5000, 3)
  ```
  The width of the vertex posterior is $\sqrt{\mathrm{var}(x_0) + \mathrm{var}(y_0)}$, as in N2.6.

## R2 When is a network too sure of itself? (about 1.5 hours)

<p align="center"><img src="../../docs/img/reliability/calibration_shapes.gif" width="760" alt="Animation: a posterior becomes too narrow, too wide and shifted, and the rank histogram and the coverage curve change with it"></p>

**Goal:** make a network overconfident on purpose, recognize it from its ranks, and improve it.

**Data:** the first 3000 and the first 30 000 events of `data/n3_full_train.h5`; the 5000 test events.

**From the package:** `AutoregressiveFlow`, `fit`, and your code of R1.

**At the meeting.** *Figure:* the coverage curves of the four networks (R2.4). *Why:* the training loss falls all the
time. Why do the posteriors get worse?

**R2.1** *(easy)* Too few events, too many epochs. Train the network of N3.1 on only 3000 events for 600 epochs and
keep the state after the last epoch. Show the training and the validation loss. When does the validation loss turn?

**R2.2** *(easy)* The 100 intervals of R1.1 for this network, next to those of your network of N3.1. How many hold the
truth now, of the 100 and of all 5000?

**R2.3** *(easy)* Its rank histograms and its coverage curve. Which shape do the ranks have, and what does it mean?
Then draw the rank histogram of $E$ for the 3000 events that it was trained on. What is different, and why must a check
use new events?

**R2.4** *(easy)* Two remedies. (a) Go back to the epoch with the lowest validation loss. (b) Train on 30 000 events
for 50 epochs. Draw the coverage curves of the energy for four networks in one figure: R2.1, both remedies and N3.1.
Which remedy helps more?

**Deliverables:** the loss curves with the turning point (R2.1); the intervals of both networks with their counts
(R2.2); the rank histograms, also for the training events, and the coverage curve (R2.3); the four coverage curves with
their values at 68 % (R2.4).

**Hints**
- R2.1: `restore_best=False` keeps the last epoch. By default, `fit` leaves the network in the state with the lowest
  validation loss, so your networks of 2b were partly protected. `every=None` saves no snapshots in between, which keeps
  the file small. The exact turning point depends on the seed.
  ```python
  import torch
  from prob_reco_sbi.npe import AutoregressiveFlow, fit, load_pairs, save_model

  theta_train, x_train = load_pairs("data/n3_full_train.h5", "charge+time")
  val = (theta_train[-10_000:], x_train[-10_000:])
  torch.manual_seed(1)
  small = AutoregressiveFlow(obs_dim=64)
  history = fit(
      small, theta_train[:3000], x_train[:3000], epochs=600, validation=val, seed=1, restore_best=False, every=None
  )
  ```
- R2.3: compare with the animation above and with the
  [table of the shapes](../../docs/reliability.md#reading-the-shapes). The training events are `theta_train[:3000]` and
  `x_train[:3000]`; in 20 bins, 150 ± 23 events are expected in each.
- R2.4: first keep the network of R2.1, `save_model("data/r2_small.pt", small, history)`: `history.restore_best(small)`
  overwrites it with the state of the lowest validation loss. `history.best_epoch` is the epoch of that state.
- R2.4: for (b) keep `validation=val` and leave out `restore_best=False`. See
  [`overfitting.gif`](../../docs/reliability.md#too-few-events) for another network on another detector.

## R3 What if the detector is not the simulator? (about 1.5 hours)

<p align="center"><img src="../../docs/img/reliability/predictive_check.gif" width="760" alt="Animation: samples are drawn from the posterior of an observed event, one event is simulated with each, and the band of the simulated charges is compared with the observed charges"></p>

**Goal:** your network learned from simulated events. What happens when the real detector is a little different, and
how can you notice it without knowing the truth?

**Data:** your network of N3.1; the test events, some of them with two dead sensors; `data/r3_less_light.h5`.

**From the package:** `observations` (turns charges and times into the input of the network) and `simulate`, the
simulator as a function.

**At the meeting.** *Figure:* the predictive checks with dead sensors and with less light, side by side (R3.3, R3.4).
*Why:* what can the predictive check see, and what can it not see? *To close the course:* back to the first lines of
this sheet. Your network says 2.3 ± 0.1 MeV for a real event. What do you check before you believe the ± 0.1, in which
order, and what can still be wrong after that?

**R3.1** *(easy)* Two dead sensors. Set the charges of sensors 4 and 5 to zero in all test events, as if these two
sensors had died. Draw the coverage curve of your network for these events, and compare the median width of the vertex
posterior before and after. Does the network warn you?

**R3.2** *(medium)* A check that needs no truth. Take the test event 370, on the side of the sensors 4 and 5, as it is.
Draw 200 samples from its posterior and simulate one event with each. Draw the band that holds 95 % of the simulated
charges of every sensor, with the observed charges on top. How many of the 32 charges lie outside? How many do you
expect?

**R3.3** *(easy)* The same check for the same event with the two dead sensors. Which sensors stand out? Where did the
vertex and the energy move? Show both posteriors on your event display of N3.2.

**R3.4** *(easy)* Ten percent less light, for example because the scintillator has aged. For the events of
`data/r3_less_light.h5`, draw the rank histograms of $x_0$, $y_0$ and $E$ and give the coverage at 68 %. Then make the
predictive check for the event 52 of this file. What is wrong, and what does the check say? How would you notice the
problem in a real experiment?

**Deliverables:** the coverage curve and the widths with dead sensors (R3.1); the predictive check of the normal event
(R3.2) and with dead sensors (R3.3), with the number of charges outside; the rank histograms, the coverage and the
predictive check with less light (R3.4).

**Hints**
- R3.1: [`photons_dead.gif`](../../docs/reliability.md#when-the-detector-is-not-the-simulator) shows what a dead sensor
  does to the network.
- R3.1: a sensor without charge has no hit time (NaN), as in the data of stage 1.
  ```python
  from prob_reco_sbi.flash import load
  from prob_reco_sbi.npe import observations

  data = load("data/n3_full_test.h5")
  charge, time_mean = data.response.charge.copy(), data.response.time_mean.copy()
  charge[:, [4, 5]] = 0
  time_mean[:, [4, 5]] = np.nan
  x_dead = observations(charge, time_mean, "charge+time")
  ```
- R3.2: `simulate` takes arrays of vertices and energies and simulates one event for each entry:
  ```python
  from prob_reco_sbi.flash import simulate

  s = flow.sample(x[370], 200, seed=1).numpy()  # [200, 3]
  simulated = simulate(s[:, 0], s[:, 1], s[:, 2], seed=1).response.charge  # [200, 32]
  low, high = np.percentile(simulated, [2.5, 97.5], axis=0)
  ```
  The observed charges are `load("data/n3_full_test.h5").response.charge[370]`, not `x[370]`: that is the input of the
  network. For R3.3, use `x_dead[370]` and `charge[370]` of the hint to R3.1.
- R3.3: [`dead_sensors.gif`](../../docs/reliability.md#when-the-detector-is-not-the-simulator) shows other sensors and
  another event. Networks with other seeds move the vertex by different amounts, because none of them has seen such an
  event.
- R3.4: `load_pairs` and `load` read the new file as usual. Simulate with `simulate` as before, that is with the normal
  light yield: in a real experiment you would not know that the light has changed.
- R3.4: the expected charge of sensor $j$ is $\mu_j = Y E \kappa_j(x_0, y_0)$ with the light yield $Y$. What does a
  smaller $Y$ look like to the network? And what could you do with events of a known energy?

## RB Bonus (2 to 3 hours)

**RB1** *(medium)* The whole posterior at once. The highest-density region of level $\alpha$ is the smallest region
that holds the fraction $\alpha$ of the posterior, for $x_0$, $y_0$ and $E$ together. It holds the truth when at most
the fraction $\alpha$ of the samples has a higher density $\hat q(\theta \mid x)$ than the truth. Draw its coverage
curve for your network and for the network of R2.1.

**RB2** *(easy)* An ensemble. Train the network of R2.1 with three seeds and mix their samples, a third from each. How
does the coverage change, and why?

**RB3** *(medium)* Many predictive checks. Count the charges outside the band for the first 100 test events, with and
without the dead sensors, and for the first 100 events with less light. Draw the three histograms.

**RB4** *(easy)* Your own animation, for example the rank histogram during the training of R2.1.

**Hints**
- RB1: `flow.log_prob(theta, x)` is the logarithm of the density. Go through the samples one by one, because all
  densities at once need several GB:
  ```python
  import torch

  with torch.no_grad():
      truth = flow.log_prob(torch.as_tensor(theta), x)  # [5000]
      denser = np.mean([(flow.log_prob(s, x) > truth).numpy() for s in flow.sample(x, 500, seed=1)], axis=0)  # [5000]
  ```
  The package version is `density_ranks`.
- RB2: `np.concatenate` along the first axis mixes the samples.
- RB3: simulate all samples of all events with one call: `s.reshape(-1, 3)` turns `[200, 100, 3]` into `[20000, 3]`,
  and `.reshape(200, 100, 32)` brings the charges back.
- RB4: `fit(..., every=10)` keeps a snapshot every tenth epoch, and `history.restore(small, i)` loads snapshot `i`.
