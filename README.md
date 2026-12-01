# Leak-a-Boo

Code for the paper _Leak-a-Boo: Finding Leaks During Step Testing with GNNs and Hydraulic Models_.

A graph neural network (GNN) is trained on simulated step-testing campaigns to rank the junctions of a district metered area (DMA) by their probability of being the leak location. It uses the inlet flow and the sensor pressure residuals recorded after each valve closure. A single model is used after any number of closures. The GNN is compared with step testing alone (zones ranked by their excess flow drop), with a model-based correlation method and with the same GNN without pressures.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/<user>/leak-a-boo.git
cd leak-a-boo
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Data

Download the following files from the BattLeDIM record on Zenodo (https://zenodo.org/records/4017659) and put them in `data/`:

- `L-TOWN.inp`: nominal model, used for training and for the residuals.
- `L-TOWN_Real.inp`: "real" network, with different pipe roughness, diameters, lengths and demands, used for the robustness test.
- `2018_SCADA_Flows.csv` (optional): flows measured in 2018, only needed to check the per-step demand variation quoted in Section III-D with `python scripts/scada_step_variation.py`.

The data files are not included in this repository. They are freely available on Zenodo, and `L-TOWN_Real.inp`, with its year-long demand patterns, is too large to keep here.

### Using another network

The code works with any EPANET model. In `config/default.yaml`, set `inp_file` to the model, list in `inlet_links` the links through which water enters the DMA, and list in `outlet_links` every other link between the DMA and the rest of the network. The code keeps what lies between them and feeds each inlet from a reservoir with the head it has in the full model at the start of the test. Also change `sensors` and, if needed, `start_h`. With `inlet_links: auto` (the default), the DMA is the part fed by the reservoirs through PRVs, which is the case of Area A in L-Town.

## Running

```bash
pytest                                            # optional, about 5 seconds
python -m leakaboo all --config config/quick.yaml # optional, small test run
python -m leakaboo all                            # full run (Experiments 1 and 2)
python -m leakaboo stats                          # figures quoted in Section III
```

`all` runs the four main steps in order. They can also be run one at a time, for example to train again without simulating again:

```bash
python -m leakaboo prepare
python -m leakaboo generate
python -m leakaboo train
python -m leakaboo evaluate
```

All parameters are in `config/default.yaml`. `config/quick.yaml` is the same with 600 campaigns and one repetition, and writes to `outputs_quick/` so it does not mix with the full run.

`train` keeps the models that already exist, so an interrupted run can be resumed. Delete `outputs/models/` to train again after changing the configuration.

| Step       | What it produces                                                                     | Time (laptop, to be confirmed) |
| ---------- | ------------------------------------------------------------------------------------ | ------------------------------ |
| `prepare`  | DMA model, zones, nominal runs, leak signatures of the 657 junctions, splits, figure | a few minutes                  |
| `generate` | 10 000 + 4 500 simulated campaigns, one reading per minute                           | about 1 hour                   |
| `train`    | GNN in 3 repetitions, GNN without pressures in the first                             | a few hours on CPU             |
| `evaluate` | results table for 0 to 4 closures, all leaks and small and large leaks               | a few minutes                  |

The noise is added when the data are read, from the stored noise-free values and random draws, so changing a noise level does not require `generate` again. Changing anything else in `step_test`, `simulation`, `uncertainty`, `leaks` or `dataset.n_*` does.

## How it works

```mermaid
flowchart TD
    CFG[/"config/default.yaml"/]
    INP[/"data/L-TOWN.inp<br/>data/L-TOWN_Real.inp"/]

    subgraph P ["1. prepare (cli.prepare)"]
        P1["network.extract_dma<br/>keep Area A only"]
        P2["network.build_dma<br/>junctions, pipes, sensors, inlets"]
        P3["network.build_zones<br/>Louvain groups joined into K zones"]
        P4["simulate.Simulator.run<br/>leak-free run"]
        P6["simulate.signatures<br/>leak at each junction"]
        P5["node splits 70/15/15<br/>evaluate.figure"]
        P1 --> P2 --> P3 --> P4 --> P6 --> P5
    end

    subgraph G ["2. generate (cli.gen)"]
        G1["simulate.generate<br/>parallel workers"]
        G2["simulate._campaign<br/>random leak, demands, background leakage, noise draws"]
        G3["simulate.Simulator.run<br/>EPANET 2.2, one reading per minute, with closures"]
        G1 --> G2 --> G3
    end

    subgraph T ["3. train (cli.train)"]
        T1["model.residuals<br/>simulate.observe adds the noise,<br/>minus leak-free"]
        T2["model.Features<br/>node and pipe attributes"]
        T3["model.train<br/>random number of closures per batch,<br/>early stopping"]
        T1 --> T2 --> T3
    end

    subgraph E ["4. evaluate (cli.evaluate)"]
        E1["evaluate.step_test, fit_tau<br/>evaluate.correlation"]
        E2["model.predict<br/>GNN, GNN without pressures"]
        E3["evaluate.metrics<br/>evaluate.table"]
        E1 --> E3
        E2 --> E3
    end

    CFG --> P
    INP --> P
    P -->|"outputs/network/"| G
    G -->|"outputs/data/main.npz<br/>outputs/data/real.npz"| T
    T -->|"outputs/models/*.pt"| E
    E --> RES[/"outputs/results.md<br/>outputs/results.json"/]
```

### 1. `prepare`

Function `prepare` in `cli.py`.

1. `_load_dma_model` reads each `.inp` file and calls `network.extract_dma`, which removes the pump, the tank and the third PRV, so only Area A is left. The real model's year-long demand patterns are cut to one night (`real_day`). The nominal model has a weekly pattern, of which the first day, a weekday, is used. The results are `outputs/network/dma.inp` and `dma_real.inp`.
2. `network.build_dma` lists the 657 junctions, the 762 pipes, the 29 sensors and the two inlets (PRV-1 and PRV-2) and saves them in `dma.json`.
3. `network.build_zones` splits the DMA into K = 5 zones (`zones_K5.json`). It finds groups of junctions with the Louvain algorithm and joins them into zones, from the farthest from the inlets to the nearest, so that every closure leaves the rest connected to an inlet and, if `max_cut` is set, needs at most that many closed pipes (4 by default). Campaigns with fewer closures are the first steps of these campaigns (`Zones.truncate`).
4. `simulate.Simulator` resamples the demand patterns to one value per minute, gives every demand its own pattern and sizes the background leakage. `Simulator.run` simulates the campaign without a leak and with nominal demands (`nominal_K5.npz`), the values subtracted from the measurements later.
5. `simulate.signatures` simulates a leak of median size at each junction in turn (`signatures_K5.npz`), for the correlation baseline.
6. The junctions are split at random into training, validation and test sets, once per repetition (`split.npz`), and `evaluate.figure` draws the zones (`zones_K5.pdf`).

### 2. `generate`

Function `gen` in `cli.py`, which calls `simulate.generate`.

1. `simulate.generate` starts one worker per CPU core. Each worker creates a `simulate.Simulator`, which keeps the network in memory.
2. For each campaign, `simulate._campaign` draws a leak junction (with a probability proportional to its pipe length) and size, demand factors (per campaign and per step, global and per junction), background-leakage factors, and the random draws of the measurement noise, all from a seed based on the campaign number.
3. `Simulator.run` changes the model, adds the background leakage and the leak as emitters and the pipe closures as timed controls, runs EPANET 2.2 with pressure-driven demand and one reading per minute, and averages the readings of each step. A run that does not converge is repeated with damping; a campaign that still fails is discarded and counted.
4. The 10 000 campaigns on the nominal model go to `outputs/data/main.npz`. Then 4 500 campaigns are simulated on the real network, with leaks at every junction, and go to `outputs/data/real.npz`. Each repetition evaluates the campaigns at its own test junctions.

### 3. `train`

Function `train` in `cli.py`.

1. `_subset` and `model.residuals` select the training and validation campaigns, add the noise (`simulate.observe`) and subtract the leak-free values.
2. `model.Features` builds the inputs: the standardized elevation, sensor flag, isolation step and distances of each junction, the pressure and flow residuals with their masks, and the standardized log-length and diameter of each pipe. Steps after the last closure carried out are set to zero and flagged.
3. `model.train` builds the model with `model.make_model` (a `model.GNN` with `model.GINE` layers and a virtual node) and trains it with a random number of closures in each batch, until the validation loss stops improving.
4. The GNN is trained in each repetition, and the GNN without pressures in the first. The models are saved in `outputs/models/`.

### 4. `evaluate`

Function `evaluate` in `cli.py`.

1. For 0 to 4 closures, `evaluate.fit_tau` chooses the step-testing threshold on the validation set, `evaluate.step_test` ranks the zones, and `evaluate.correlation` gives the model-based scores.
2. `model.predict` gives the scores of the learned methods.
3. `evaluate.metrics` computes the length of pipe inspected before the leak is found, the top-10 accuracy, the zone accuracy (always with the five zones) and the distance from the most likely junction to the leak, with expected values when junctions are tied. This is done on the simulated test campaigns and on the real network, in each repetition, for all leaks and separately for leaks below and above the median size.
4. `evaluate.table` writes `outputs/results.md` and `outputs/results.json`, with the mean and standard deviation over the repetitions.

## Files

| File                       | Paper section | Main functions                                       |
| -------------------------- | ------------- | ---------------------------------------------------- |
| `src/leakaboo/network.py`  | III-B, III-C  | `extract_dma`, `build_dma`, `build_zones`            |
| `src/leakaboo/simulate.py` | III-D, III-E  | `Simulator.run`, `observe`, `generate`, `signatures` |
| `src/leakaboo/model.py`    | III-F         | `residuals`, `Features`, `GNN`, `train`, `predict`   |
| `src/leakaboo/evaluate.py` | III-G, III-H  | `step_test`, `correlation`, `metrics`, `figure`      |
| `src/leakaboo/cli.py`      | III-I         | `prepare`, `gen`, `train`, `evaluate`, `stats`       |
| `tests/test_pipeline.py`   |               | tests on a small synthetic network                   |

## Outputs

```
outputs/
├── network/   dma.inp, dma_real.inp, dma.json, zones_K5.json, nominal_K5.npz, signatures_K5.npz, split.npz, zones_K5.pdf
├── data/      main.npz, real.npz (noise-free values and noise draws)
├── models/    gnn_K5_r*.pt, gnn_flow_only_K5_r0.pt
└── results.md, results.json
```

## Literature search

The query used in Scopus to check that no previous study combines step testing with machine learning:

```
TITLE-ABS-KEY(("step test*" OR "valve operation*" OR "valve closure*" OR "valve manipulation" OR "active leak*" OR "active fault") AND leak* AND (locali* OR isolat*) AND ("neural network*" OR "machine learning" OR "deep learning" OR graph* OR "data-driven" OR classif* OR "artificial intelligence"))
```
