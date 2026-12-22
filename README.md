# prob-reco-sbi

[![CI](https://github.com/ArseniiGav/prob-reco-sbi/actions/workflows/ci.yml/badge.svg)](https://github.com/ArseniiGav/prob-reco-sbi/actions/workflows/ci.yml)
[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Probabilistic event reconstruction with simulation-based inference** is a course for bachelor students. To
reconstruct an event is to infer where it happened and how much energy it deposited from the response of a detector.
Here the aim is the full posterior distribution of these parameters, not only a best estimate. The course starts with
**A Flash in the Dark**, a photon-transport simulation of a toy two-dimensional scintillation detector with switchable
optical processes. The later stages train neural posterior estimators on its data and then check whether their
posteriors can be trusted. This repository holds the simulation package `prob_reco_sbi.flash`, the one-dimensional
normalizing flows `prob_reco_sbi.flows1d`, the neural posterior estimators and their checks `prob_reco_sbi.npe`, the
documentation and the tasks for the students.

<p align="center">
  <img src="docs/img/flash_photons.gif" width="270" alt="Animation of the photons of one event spreading through the toy detector">
  <img src="docs/img/npe/posterior_training.gif" width="520" alt="Animation: the posterior samples of one event on the event display while a network learns them">
  <img src="docs/img/reliability/same_flash_again.gif" width="794" alt="Animation: the same flash of light is simulated forty times; two networks answer with a region every time; on the left the regions are as large as the scatter of the answers and mostly hold the true vertex, on the right they are tiny and miss it">
  <br>
  <em>Top left: the photons of one event fly out from the vertex at the speed of light in the medium. Scatterings and
  wall reflections appear as markers, absorbed photons turn gray, and detected photons light up their sensor (black: no
  light, green: most light). The event has 0.3 MeV, below the energy range of the default prior, so that its few hundred
  photons can be followed one by one. Top right: the posterior of one event while a network learns it, from the spread
  of the prior to the vertex, with the energy and the loss (stage 2b). Bottom: can the network be trusted? The same
  flash is simulated again and again, and two networks say where it was. The regions that the left one claims are as
  large as the real scatter of its answers: it is reliable. The right one, trained on too few events, claims an error
  ten times too small (stage 3).</em>
</p>

## Course roadmap

| stage | content                                                                                                                  | status           |
|-------|--------------------------------------------------------------------------------------------------------------------------|------------------|
| 1     | **A Flash in the Dark**: the toy detector, its data and the tasks about the data ([tasks](tasks/stage1_flash/README.md)) | released (0.1.0) |
| 2a    | **Normalizing flows in one dimension**: the density model of NPE ([tasks](tasks/stage2a_flows/README.md))                | released (0.2.0) |
| 2b    | **Neural posterior estimation** (NPE) of the vertex and the energy from the detector response ([tasks](tasks/stage2b_npe/README.md)) | released (0.3.0) |
| 3     | **Reliability of the posteriors**: do they hold the truth as often as they claim, and do events simulated from them look like the data? ([tasks](tasks/stage3_reliability/README.md)) | released (0.4.0) |

The index of the tasks, with the documentation and the guided notebook of every stage, is
[tasks/README.md](tasks/README.md).

For background on simulation-based inference, see K. Cranmer, J. Brehmer and G. Louppe,
[The frontier of simulation-based inference](https://doi.org/10.1073/pnas.1912789117),
*Proc. Natl. Acad. Sci. USA* **117**, 30055 (2020).

## The toy detector

<p align="center">
  <img src="docs/img/detector.png" width="640" alt="Sketch of the toy detector: a disc with 32 photosensor arcs on its wall">
</p>

A disc of radius 1 m carries 32 photosensors on its wall. An event at the vertex $(x_0, y_0)$ with the energy $E$ emits
on average 1000 photons per MeV, in random directions, at an unknown time $t_0$. Every photon is tracked until its fate.
On the way it can undergo four processes:

1. **absorption** in the bulk (absorption length 1.5 m);
2. **Rayleigh scattering** in the bulk (scattering length 2 m, phase function $\propto 1 + \cos^2\theta$);
3. **reflection** on the wall between the sensors (probability 0.5, diffuse or specular);
4. **detection** by a sensor, with a Gaussian time jitter of 1 ns.

The first three can be switched off, one by one. For every sensor the detector records the number of hits (the charge),
their mean time and the first time. Reconstructing $(x_0, y_0, E)$ from this response is the inverse problem of the
course. The model, with all equations, is in [docs/physics.md](docs/physics.md).

| parameter                         | default                                              |
|-----------------------------------|------------------------------------------------------|
| detector radius $R$               | 1.0 m                                                |
| sensors                           | 32 arcs of 0.10 m (photocoverage 0.509)              |
| light yield $Y$                   | 1000 photons/MeV, Poisson-distributed photon number  |
| speed of light $c_n$              | 0.2 m/ns                                             |
| absorption length $\lambda_a$     | 1.5 m                                                |
| scattering length $\lambda_s$     | 2.0 m                                                |
| wall reflectivity $\rho$          | 0.5, diffuse (Lambertian)                            |
| detection efficiency, time jitter | 1.0, 1 ns                                            |
| dark noise                        | off (rate per sensor; readout window 100 ns)         |
| prior                             | vertex uniform in the disc; $E$ uniform in [0.5, 5] MeV; $t_0$ uniform in [0, 10] ns |

## Installation

Python 3.10 or newer on Linux, macOS or Windows; a laptop is enough (CPU only, no GPU needed). The environment takes
about 2 GB of disk.

```bash
git clone https://github.com/ArseniiGav/prob-reco-sbi.git
cd prob-reco-sbi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
python -m pytest                                 # fast tests (the "deselected" ones are the slow tests)
python -m ipykernel install --user --name prob-reco-sbi --display-name "Python (prob-reco-sbi)"
```

The last line registers the environment as the Jupyter kernel that the notebooks use. In every new terminal, activate
the environment again (`source .venv/bin/activate`), and start JupyterLab from it with `python -m jupyter lab`.

Windows commands, a smaller CPU-only PyTorch, GPU builds, Intel Macs, `uv`, clusters and common problems:
[docs/install.md](docs/install.md).

## Quick start

On the command line (`python -m prob_reco_sbi.flash` works the same way):

```bash
flashsim presets                                        # the physics presets and the default parameters
flashsim generate -n 10000 --seed 1                     # 10 000 events -> data/flash_full_n10000_seed1.h5
flashsim generate --preset straight -n 2000 --seed 2 --save-hits   # straight light, every hit stored
flashsim info data/flash_full_n10000_seed1.h5           # datasets, configuration, provenance
flashsim generate --help                                # every option
```

In Python:

```python
from prob_reco_sbi.flash import generate, load, network_input, preset, save

data = generate(10_000, config=preset("full"), seed=1)  # on the GPU if there is one, else on the CPU
save(data, "data/flash_full.h5")
data = load("data/flash_full.h5")

data.truth.x, data.truth.y, data.truth.energy  # true event parameters, shape [10000]
data.response.charge  # hits per sensor, [10000, 32]
data.response.time_mean  # mean hit time per sensor [ns], NaN for sensors without hits
data.photons.n_detected  # photon bookkeeping per event
x = network_input(data.response.charge, data.response.time_mean)  # network input, [10000, 64]
```

[examples/quickstart.py](examples/quickstart.py) is a complete short script, and
[notebooks/00_quickstart.ipynb](notebooks/00_quickstart.ipynb) a guided first look at the data. A CPU simulates
thousands of events of the default model per second.

## Physics presets and options

The presets form a cumulative physics ladder: each one switches on one more optical process.

| preset           | absorption | scattering | reflection |
|------------------|------------|------------|------------|
| `straight`       | off        | off        | off        |
| `absorb`         | on         | off        | off        |
| `absorb-scatter` | on         | on         | off        |
| `full` (default) | on         | on         | on         |

Every parameter can be changed on top of a preset: on the command line (`--preset straight --reflection --n-sensors
16`) or in Python with the same names (`preset("straight", reflection=True, n_sensors=16)`).

| group     | options of `flashsim generate`                                                                              |
|-----------|-------------------------------------------------------------------------------------------------------------|
| geometry  | `--radius`, `--n-sensors`, `--sensor-width`                                                                 |
| light     | `--light-yield`, `--photon-statistics {poisson,fixed}`, `--speed-of-light`                                  |
| bulk      | `--absorption/--no-absorption`, `--absorption-length`, `--scattering/--no-scattering`, `--scattering-length` |
| wall      | `--reflection/--no-reflection`, `--reflectivity`, `--reflection-model {diffuse,specular}`                   |
| sensors   | `--detection-efficiency`, `--time-jitter`, `--dark-rate` (Hz per sensor), `--readout-window`                |
| prior     | `--r-max`, `--energy-min`, `--energy-max`, `--t0-min`, `--t0-max`, `--fixed-vertex X Y`, `--fixed-energy E` |
| transport | `--max-steps`                                                                                               |
| run       | `--preset`, `-n`, `--seed`, `--device {auto,cpu,cuda}`, `-o`, `--overwrite`, `--save-hits`, `--save-tracks K`, `--track-photons P`, `--first-event-id`, `--photons-per-chunk`, `--threads`, `--no-progress`, `-v`/`-q` |

What each switch does in the simulation is described in [docs/physics.md](docs/physics.md#what-the-switches-do).

## Data format

One HDF5 file per run. The configuration and the provenance (seed, device, versions, creation time, command line) are
stored as attributes of the file.

| group       | content                                                                                     |
|-------------|---------------------------------------------------------------------------------------------|
| `/truth`    | `event_id`, `x`, `y`, `energy`, `t0`                                                        |
| `/response` | `charge`, `time_mean`, `time_first` per event and sensor                                    |
| `/photons`  | photon bookkeeping per event: emitted, detected, absorbed (bulk, wall, sensor), lost; direct, scattered and reflected light; dark noise |
| `/hits`     | optional (`--save-hits`): every hit with its sensor, time, path length and history          |
| `/tracks`   | optional (`--save-tracks K`): photon paths of the first K events                            |
| `/detector` | sensor positions                                                                            |

Types, shapes, units and reading examples are in [docs/data_format.md](docs/data_format.md).

## Tasks

One directory per stage, indexed in [tasks/README.md](tasks/README.md):

- Stage 1, [tasks/stage1_flash/](tasks/stage1_flash/README.md): set-up (T0), the prior (T1), the detector response
  (T2), the physics ladder (T3) and event displays (T4), plus a bonus on the way to inference (T5). The data of T1 to
  T4 can be made on any operating system with `python examples/make_task_data.py`.
- Stage 2a, [tasks/stage2a_flows/](tasks/stage2a_flows/README.md): the target and the oracle map (F1), planar and
  radial flows written by hand (F2, F3), splines (F4), the uniform base (F5) and animations (F6), plus the bonus tasks
  B1 and B2.
- Stage 2b, [tasks/stage2b_npe/](tasks/stage2b_npe/README.md): one parameter with an exact posterior (N1), the chain
  of conditional flows and the exact posterior of three parameters (N2), the full detector (N3), two modes (N4) and a
  flow from a library (N5), plus the bonus tasks NB1 and NB2. The data can be made on any operating system with
  `python examples/make_npe_data.py`.
- Stage 3, [tasks/stage3_reliability/](tasks/stage3_reliability/README.md): does 68 % mean 68 % (R1), networks that are
  too sure of themselves (R2) and a detector that differs from the simulator (R3), plus the bonus tasks RB1 to RB4.

## Stage 2a: normalizing flows in one dimension

Neural posterior estimation describes the posterior with a normalizing flow. Stage 2a introduces flows where everything
can be drawn and compared with the exact answer: one dimension. The subpackage `prob_reco_sbi.flows1d` (PyTorch,
written from scratch, no new dependencies) has affine, planar, radial and rational-quadratic spline transforms, a
Gaussian and a uniform base, maximum-likelihood training and the exact KL divergence to the target.

- [docs/flows.md](docs/flows.md): the maths, from the change of variables to the transforms and the oracle map, with
  reference figures and animations, and where a one-dimensional flow is used in a real experiment (the NFDE
  likelihood model of [NeuroMCT](https://doi.org/10.1038/s42005-026-02499-6), Commun. Phys. 2026)
- [notebooks/01_flows_1d.ipynb](notebooks/01_flows_1d.ipynb): a guided first look at the package
- [examples/flows_quickstart.py](examples/flows_quickstart.py): one spline fit from the command line, checked against
  the truth (about ten seconds on a CPU; writes `data/flows_quickstart.png`)
- [tasks/stage2a_flows/](tasks/stage2a_flows/README.md): the tasks F1 to F6 and the bonus B1 and B2

```python
from prob_reco_sbi.flows1d import Flow, RQSpline, camel, fit, kl_to_truth

target = camel()  # the target of the tasks: a mixture of three Gaussians
x = target.sample(20_000, seed=11)
flow = Flow([RQSpline(bins=16)])  # a rational-quadratic spline on a standard normal base
fit(flow, x, steps=2000, lr=1e-2)  # maximum likelihood (forward KL) with Adam
print(kl_to_truth(flow, target))  # exact KL divergence to the target, in nats
```

## Stage 2b: neural posterior estimation

A network learns the posterior of the vertex and the energy given the detector response $x$,
$\hat q(x_0, y_0, E \mid x)$, from simulated events. The subpackage `prob_reco_sbi.npe` (PyTorch, written from scratch)
makes the spline flow of 2a conditional on the observations and chains three of them by the product rule. It maps the
parameters to coordinates without the edges of the prior, trains by maximum likelihood on simulated pairs, and gives
the exact posteriors of the toy where it has a likelihood formula. The library flow of the stage comes from
[zuko](https://github.com/probabilists/zuko), a library of normalizing flows in PyTorch, in the `analysis` extra.

- [docs/npe.md](docs/npe.md): the maths, from the loss to the chain, the coordinates, the exact references, two
  modes and the library, with figures and animations
- [notebooks/02_npe.ipynb](notebooks/02_npe.ipynb): a guided first look at the package
- [examples/npe_quickstart.py](examples/npe_quickstart.py): train the chain and draw the posterior of a new event from
  the command line (writes `data/npe_quickstart.png`); [examples/make_npe_data.py](examples/make_npe_data.py): the
  data of the tasks
- [tasks/stage2b_npe/](tasks/stage2b_npe/README.md): the tasks N1 to N5 and the bonus NB1 and NB2

```python
from prob_reco_sbi.flash import generate, preset, simulate
from prob_reco_sbi.npe import AutoregressiveFlow, fit, to_pairs

theta, x = to_pairs(generate(22_000, config=preset("full"), seed=1))  # pairs: theta = (x0, y0, E), x [22000, 64]
flow = AutoregressiveFlow(obs_dim=64)  # three conditional spline flows, x0 then y0 then E
fit(flow, theta, x, epochs=20, val_fraction=1 / 11)  # maximum likelihood on the pairs
event = simulate(0.5, 0.3, 2.0, seed=7)  # a new event
samples = flow.sample(to_pairs(event)[1][0], 1000)  # its posterior: [1000, 3] samples
```

## Stage 3: reliability of the posteriors

A posterior claims how well the vertex and the energy are known. Simulated events, whose truth is known, show whether
these claims are right: a 68 % interval should hold the truth for 68 % of the events. A real event has no known truth,
but events simulated from its posterior should look like it.

- [docs/reliability.md](docs/reliability.md): the two checks, explained with animations: the coverage and the rank of
  the truth (simulation-based calibration), how to read their shapes, overfitting, the predictive check, and what
  happens when the detector is not the simulator
- [notebooks/03_reliability.ipynb](notebooks/03_reliability.ipynb): a guided first look at the checks
- [tasks/stage3_reliability/](tasks/stage3_reliability/README.md): the tasks R1 to R3 and the bonus RB1 to RB4

```python
from prob_reco_sbi.npe import expected_coverage, posterior_ranks

theta_test, x_test = to_pairs(generate(5000, config=preset("full"), seed=2))  # new events with known truth
samples = flow.sample(x_test, 1000)  # [1000, 5000, 3]: 1000 posterior samples of every event
ranks = posterior_ranks(samples, theta_test)  # the fraction of the samples below the truth
print(expected_coverage(ranks, [0.68, 0.95]))  # how often the 68 % and the 95 % intervals hold the truth
```

## Development

`python -m pytest` runs the fast tests, `python -m pytest -m slow` the slow ones, and `pre-commit run --all-files` the
lint and format checks (install the hooks once with `pre-commit install`). Continuous integration runs all of this on
Linux (Python 3.10 to 3.14), macOS and Windows. Reproducibility of the simulations: [docs/physics.md](docs/physics.md#random-numbers-and-reproducibility);
clusters: [examples/cluster](examples/cluster/README.md); changes between versions: [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use this material, please cite it as described in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite
this repository").

## License

[MIT](LICENSE)
