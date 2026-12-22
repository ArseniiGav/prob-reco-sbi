# Reliability of the posteriors

A posterior makes a claim: "with a probability of 68 %, the true energy lies between 2.2 and 2.4 MeV". This page shows
how to check such claims when there is no exact posterior to compare with. The tasks are in
[tasks/stage3_reliability/](../tasks/stage3_reliability/README.md), and the code is part of the package
`prob_reco_sbi.npe`. The notation is that of [npe.md](npe.md); only $u$ and $\alpha$ get a new meaning here.

## The idea

Repeat a measurement many times, and the results scatter. An error bar is reliable if it is as large as this scatter.
The same holds for the answer of a network.

<p align="center"><img src="img/reliability/same_flash_again.gif" width="760" alt="Animation: the same flash of light is simulated forty times; two networks answer with a region every time; on the left the regions are as large as the scatter of the answers and mostly hold the true vertex, on the right they are tiny and miss it"></p>

**The same flash, again and again.** The flash is always at the same place, but the photons are random, so the sensors
count a little differently every time. Two networks answer with a region that should hold the flash with a probability
of 68 %. On the left the regions are as large as the scatter of the answers, and 27 of 40 hold the true vertex (blue).
On the right they are far too small, and none of them holds it (red). At the end the two errors are compared. The
claimed one is the distance within which 68 % of the posterior samples lie. The real one is the distance from the true
vertex within which 68 % of the answers lie. The left network claims ± 4.5 cm, and its real error is ± 4.6 cm: it is
reliable. The right one claims ± 0.7 cm, and its real error is ± 7.2 cm.

## Two checks

<p align="center"><img src="img/reliability/two_checks.png" width="760" alt="Scheme of the two checks: coverage on simulated events with known truth, and the predictive check on an observed event"></p>

**Two checks.** The first one counts how often the 68 % interval holds the truth. Every bar is the interval of one
event: blue if it holds the true value (the black line), red if it misses it. This check needs the truth, so it works
with simulated events. The second one simulates events from the posterior and compares them with the observed event. It
needs no truth, so it also works for real events.

## Coverage: does 68 % mean 68 %?

The central 68 % interval of a posterior leaves 16 % of the probability below it and 16 % above. If the posterior is
right, the interval holds the truth for 68 % of the events and misses it for 32 %. One event says nothing: its
interval holds the truth or it does not. So take many simulated events, with true parameters drawn from the prior of
the training, and count.

<p align="center"><img src="img/reliability/coverage_counting.gif" width="760" alt="Animation: the 68 % intervals of 100 simulated events appear one by one, colored by whether they hold the true energy, and the fraction that holds it settles at 68 %"></p>

**Counting.** The 68 % intervals of the energy for events at the center of the detector, where the exact posterior is
known (N1 of stage 2b). The events 1 and 9 show how a posterior becomes a bar. A blue interval holds the true energy, a
red one misses it. Of the first 100 intervals, 69 hold the truth; of 5000 intervals, 68 %.

The probability that an interval claims, here 68 %, is its **credible level** $\alpha$. The fraction of the events whose
interval holds the truth is the **coverage**. A posterior is **calibrated** if the coverage equals the credible level at
every level. One can also call it honest: it claims exactly as much as it knows.

The count fluctuates. If the true fraction is $p$, the fraction measured on $N$ events scatters around it with the
standard deviation

```math
\sigma_p = \sqrt{\frac{p (1 - p)}{N}}
```

For $p = 0.68$ this is 4.7 % with 100 events and 0.7 % with 5000. The gray areas in the figures are the range
$p \pm 1.96 \sigma_p$, which holds 95 % of such measurements. A point far outside this range is not chance.

## The rank of the truth

An interval needs a new count for every credible level. One number per event is enough for all levels at once. Draw
$M$ samples from the posterior of the event. The **rank** of the truth $u$ is the fraction of the samples that lie
below the true value. For $u = 0.5$ the truth is in the middle of the posterior, and for $u = 0.99$ it is at the upper
edge. Every parameter has its own rank.

**Why the ranks are flat.** Collect all simulated events that gave the same observation $x$. Their true parameters are
distributed as the exact posterior $q(\theta \mid x)$: this is what the word posterior means
([`pairs_to_posterior.gif`](npe.md#from-the-density-of-the-observations-to-the-posterior) of 2b shows it). So the truth
of an event is simply one more draw from the exact posterior. If the $M$ samples come from the same distribution,
nothing distinguishes the truth from them. It is as likely to be the smallest of all as the largest, or to have any
other place in between. Every rank is equally likely, and the histogram of the ranks of many events is flat.

<p align="center"><img src="img/reliability/which_dot.gif" width="760" alt="Animation: ten dots per event, nine posterior samples and the truth; the place of the truth fills a flat histogram, until the posterior becomes too narrow and the histogram turns into a U"></p>

**Which dot is the truth?** Every row is one event: nine samples of its exact posterior and the true energy. Nothing
tells the truth apart, so it takes each of the ten places equally often. (On place 4 of 10, 3 of the 9 samples lie
below it: $u = 0.33$.) Then the posterior becomes too narrow. The samples move together, the truth stays and sticks out,
and the histogram gets the shape of a U.

Is the truth not most often near the peak of the posterior? Yes, but so are the samples, and the rank counts samples,
not MeV. You know this from 2a (F1.3): for $x$ drawn from a density with the distribution function $F$, $u = F(x)$ is
flat. The rank is this $u$, with the posterior as the density and the truth as $x$.

If the histogram differs from a flat one by more than chance, the truth can be told apart from the samples, so the
posterior is wrong. This check is called **simulation-based calibration** (SBC; Talts et al. 2018).

The ranks also give the coverage. The 68 % interval holds the truth if the rank lies between 0.16 and 0.84. For the
level $\alpha$ the limits are $(1 - \alpha)/2$ and $(1 + \alpha)/2$, which is the same as
$\lvert 2u - 1 \rvert \le \alpha$. The coverage as a function of $\alpha$ is the **coverage curve**. For a calibrated
posterior it is the diagonal.

## Reading the shapes

<p align="center"><img src="img/reliability/calibration_shapes.gif" width="760" alt="Animation: a posterior becomes too narrow, too wide and shifted, and the rank histogram and the coverage curve change with it"></p>

**Three ways to be wrong.** The exact posterior of the energy (light blue) tells where the true energies lie. The
claimed one (purple) is made too narrow, too wide and shifted on purpose. Red marks the true energies that get a rank
below 0.05 or above 0.95: they fill the first and the last bin.

| the posterior is | the ranks are | the coverage curve is | the posterior is called |
|---|---|---|---|
| right | flat | on the diagonal | calibrated, honest |
| too narrow | ∪: too many near 0 and 1 | below the diagonal | overconfident |
| too wide | ∩: too many near 0.5 | above the diagonal | underconfident |
| shifted | tilted: too many on one side | below the diagonal | biased |

If the posterior is too narrow, the truth is often outside the samples. All samples are then on one side of it, and the
rank is close to 0 or 1. If it is shifted to higher energies, most samples lie above the truth, and the ranks pile up
near 0. Overconfidence is the dangerous case: the error bars are too small, and nobody notices. An underconfident
posterior is safe, but it wastes information.

## Calibrated does not mean useful

Coverage checks whether the claims are true, not how much they say. If it rains on 30 % of the days, the forecast
"rain with a probability of 30 %" on every single day is calibrated, and useless.

<p align="center"><img src="img/reliability/calibrated_not_sharp.gif" width="760" alt="Animation: the sensors are read out as 1, 2, 4, 8 and 32 channels; the posterior of the vertex shrinks while the coverage curve stays on the diagonal"></p>

**The same coverage, different widths.** The 32 sensors of the full detector are read out as 1, 2, 4, 8 and 32
channels, and a network is trained on the charges of each readout. The coverage of all five networks stays within
about 3 % of the diagonal. With one channel, the total charge, the vertex of this event is known to 0.7 m. With 32
channels it is known to 4 cm.

So a posterior needs two numbers: its coverage and its width.

## Too few events

The unreliable network of the first animation was trained on only 2000 events. What went wrong? The loss on the training
events falls as long as the training goes on. With few events, the network starts to memorize them: it puts a narrow
peak on the true parameters of every training event. For a new event the peak is just as narrow, but the truth is often
not under it. The validation loss, measured on events that are not used for the updates, shows when this starts: it
stops falling and rises. This is **overfitting**, and it makes a network overconfident. The posteriors can become too
narrow already a little before the turn.

<p align="center"><img src="img/reliability/overfitting.gif" width="760" alt="Animation: during a training on 2000 events, the validation loss turns up; the posterior of a training event shrinks onto its true vertex, and the posterior of a new event shrinks just as much and misses its true vertex"></p>

**Memorizing.** A network is trained on only 2000 events of the preset `absorb` for 600 epochs. Left: the losses, with
the lowest validation loss at epoch 59 (dotted). Middle: the posterior of one of these 2000 events. Right: the posterior
of a new event. Both clouds become narrower than the exact posterior (blue). The first one moves onto its star: the
network knows this event by heart. The second one is just as narrow and misses its star.

<p align="center"><img src="img/reliability/posterior_mosaic.gif" width="760" alt="Animation: sixty tiles, each with the posterior of one new event around its true vertex, during the training; the clouds shrink, and the tiles turn from blue to red when their 68 % region misses the truth"></p>

**Sixty new events at once.** During the same training, every tile is one new event with its true vertex in the middle.
First the clouds shrink toward the true vertices, and most of the regions hold them (blue). After about epoch 60 the
network memorizes its training events. The clouds of the new events become small and miss (red): at the end, 1 of the 60
regions holds the truth.

By default, `fit` leaves the network in the state with the lowest validation loss. Overconfidence is not special to
this network: Hermans et al. (2022) found it for every method of simulation-based inference that they tested, each on
at least one of their test problems. So a check of the coverage belongs to every analysis.

## The predictive check

For a real event nobody knows the truth. But the event itself is known, and this is enough for a second check. If the
posterior and the simulator are right, events simulated with parameters from the posterior look like the observed one:

1. Take the charges of the observed event.
2. Draw a sample from its posterior and simulate one event with it. Repeat this many times.
3. For every sensor, find the band that holds 95 % of the simulated charges.
4. Compare: count the observed charges outside the band. For a good posterior these are at most about 5 % of the 32
   sensors: usually none, one or two.

<p align="center"><img src="img/reliability/predictive_check.gif" width="760" alt="Animation: samples are drawn from the posterior of an observed event, one event is simulated with each, and the band of the simulated charges is compared with the observed charges"></p>

**From the posterior back to the data.** Every posterior sample goes through the simulator. The simulated events form a
band for every sensor, and the observed charges are compared with it.

This is a **posterior predictive check**. The simulated events differ from each other for two reasons: the samples have
different parameters, and the simulator is random.

## When the detector is not the simulator

A network learns from simulated events, so it knows only the simulator. If the real detector is different, the posterior
can be wrong, and the network does not notice. If the simulator cannot produce the observed event at all, the guide of
Deistler et al. (2025) calls this **model misspecification**. A dead sensor is an example.

<p align="center"><img src="img/reliability/photons_dead.gif" width="760" alt="Animation: the photons of one event fly from the vertex to the wall, those that reach six dead sensors are lost; the network sees only the charges, and its posterior appears 44 cm away from the true vertex"></p>

**Why the network is fooled.** Left: the photons of one event fly to the wall. Six sensors in front of the vertex are
dead, and their photons are lost. Right: what the network gets, the charges of the sensors. It never saw a dead sensor:
for it, six dark sensors mean that the light is far away. Its posterior is 44 cm from the truth, and it claims ± 4 cm
(68 % of the samples lie within 4 cm of their median).

<p align="center"><img src="img/reliability/dead_sensors.gif" width="760" alt="Animation: the sensors in front of the vertex die one by one; the posterior stays narrow and moves away from the true vertex, and the observed charges leave the band of the predictive check"></p>

**One by one.** The same event, while the six sensors die one after the other. The posterior stays narrow and moves away
from the truth. The predictive check needs no truth to see that something is wrong: more and more charges leave the
band.

<p align="center"><img src="img/reliability/walk_past_dead_sensors.gif" width="760" alt="Animation: an event walks on a circle around the detector; the center of its posterior follows it, but in front of three dead sensors it is pushed 21 cm away, while the claimed distance stays at 3 cm"></p>

**A walk past dead sensors.** A typical event (the mean of 200 simulated ones) walks around the detector, and three
sensors at the top are dead. On the other side of the detector the posterior stays within 4 cm of it. In front of the
dead sensors it is pushed 21 cm away, and the network still claims ± 3 cm.

<p align="center"><img src="img/reliability/predictive_ring.gif" width="760" alt="Animation: the charges of simulated events, drawn outward from the wall, form a ring around the detector; with all sensors working the observed charges lie in the ring, with two dead sensors many lie outside"></p>

**The predictive check around the detector.** The charge of every sensor is drawn outward from the wall. The events
simulated from the posterior form a ring that holds 95 % of their charges. Left: all sensors work, and 30 of the 32
observed charges lie in the ring. Right: two sensors are dead, and only 23 do. No event of the simulator is dark at two
sensors and bright next to them.

## What the checks do not see

- **Coverage is an average over events.** A network can be overconfident near the wall and underconfident at the center,
  and the two can cancel. To find out, check parts of the detector separately.
- **The ranks look at one parameter at a time**, not at the correlations. The highest-density regions of the bonus task
  RB1 check $x_0$, $y_0$ and $E$ together.
- **Coverage is measured on simulated events.** It tests the network, not the simulator.
- **A passed predictive check is not a proof.** It compares charges, not parameters: a wrong posterior passes if its
  events look like the observed one. A posterior that is too narrow is an example (Deistler et al. 2025).

The two checks complement each other: the first one tests the network, the second one tests the network and the
simulator together on the data.

## In the package

| function | returns |
|---|---|
| `posterior_ranks(samples, theta)` | the rank of the truth for every event and parameter |
| `expected_coverage(ranks, levels)` | the coverage of the central intervals at the given credible levels |
| `density_ranks(model, theta, x, samples)` | the fraction of the samples with a higher density than the truth, for the highest-density regions |

```python
import numpy as np

from prob_reco_sbi.npe import expected_coverage, load_model, load_pairs, posterior_ranks

flow, history, info = load_model("data/n3_chain_default.pt")  # the network of task N3.1
theta, x = load_pairs("data/n3_full_test.h5", "charge+time")  # 5000 events that were not used in the training
samples = flow.sample(x, 1000, seed=1)  # [1000, 5000, 3]
ranks = posterior_ranks(samples, theta)  # [5000, 3]
coverage = expected_coverage(ranks, np.linspace(0, 1, 101))  # [101, 3]: the coverage curves of x0, y0 and E
```

## References

- S. Talts, M. Betancourt, D. Simpson, A. Vehtari and A. Gelman, "Validating Bayesian inference algorithms with
  simulation-based calibration", arXiv:1804.06788 (2018).
- J. Hermans, A. Delaunoy, F. Rozet, A. Wehenkel, V. Begy and G. Louppe, "A trust crisis in simulation-based inference?
  Your posterior approximations can be unfaithful", Transactions on Machine Learning Research (2022), arXiv:2110.06581.
- M. Deistler, J. Boelts, P. Steinbach, G. Moss, T. Moreau, M. Gloeckler et al., "Simulation-based inference: a
  practical guide", arXiv:2508.12939 (2025).
