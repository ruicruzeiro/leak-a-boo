# Leak-a-Boo

Code for the paper *Leak-a-Boo: Finding Where Leaks Hide with Graph Neural Networks and Simulated Step Testing*.

A graph neural network (GNN) is trained on simulated step-testing campaigns to rank the junctions of a district metered area (DMA) by their probability of being the leak location. It uses the inlet flow and the sensor pressure residuals recorded after each valve closure. The GNN is compared with step testing alone and with a multilayer perceptron (MLP) that does not use the network layout.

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

Download `L-TOWN.inp` (nominal model) and `L-TOWN_Real.inp` ("real" network, with different pipe roughness, diameters, lengths and demands) from the BattLeDIM record on Zenodo (https://zenodo.org/records/4017659) and put them in `data/`.

### Using another network

The code works with any EPANET model. In `config/default.yaml`, set `inp_file` to the model, list in `inlet_links` the links through which water enters the DMA, and list in `outlet_links` every other link between the DMA and the rest of the network. The code keeps what lies between them and feeds each inlet from a reservoir with the head it has in the full model at the start of the test. Also change `sensors` and, if needed, `start_h`. With `inlet_links: auto` (the default), the DMA is the part fed by the reservoirs through PRVs, which is the case of Area A in L-Town.

## Running

```bash
pytest                                            # optional, about 5 seconds
python -m leakaboo all --config config/quick.yaml # optional, small test run, about 10 minutes
python -m leakaboo all                            # full run
```

`all` runs the four steps in order. They can also be run one at a time, for example to train again without simulating again:

```bash
python -m leakaboo prepare
python -m leakaboo generate
python -m leakaboo train
python -m leakaboo evaluate
```

All parameters are in `config/default.yaml`. `config/quick.yaml` is the same with 600 campaigns, and writes to `outputs_quick/` so it does not mix with the full run.

| Step | What it produces | Time (laptop) |
|---|---|---|
| `prepare` | DMA model, zones, nominal runs, split, figure | about 1 minute |
| `generate` | 10 000 + 1 500 simulated campaigns | 10 to 20 minutes |
| `train` | GNN and MLP for K = 1 and K = 5 | a few hours on CPU |
| `evaluate` | results table | about 1 minute |

## How it works

```mermaid
flowchart TD
    CFG[/"config/default.yaml"/]
    INP[/"data/L-TOWN.inp<br/>data/L-TOWN_Real.inp"/]

    subgraph P ["1. prepare (cli.prepare)"]
        P1["network.extract_dma<br/>keep Area A only"]
        P2["network.build_dma<br/>junctions, pipes, sensors, inlets"]
        P3["network.build_zones<br/>Louvain groups joined into K zones"]
        P4["simulate.Simulator.run<br/>leak-free run for each K"]
        P5["node split 70/15/15<br/>evaluate.figure"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    subgraph G ["2. generate (cli.gen)"]
        G1["simulate.generate<br/>parallel workers"]
        G2["simulate._campaign<br/>random leak, demands, noise"]
        G3["simulate.Simulator.run<br/>EPANET 2.2 with closures, for K = 1 and 5"]
        G1 --> G2 --> G3
    end

    subgraph T ["3. train (cli.train)"]
        T1["model.residuals<br/>measured minus leak-free"]
        T2["model.Features<br/>node and pipe attributes"]
        T3["model.train<br/>GNN and MLP, early stopping"]
        T1 --> T2 --> T3
    end

    subgraph E ["4. evaluate (cli.evaluate)"]
        E1["evaluate.step_test<br/>evaluate.fit_tau"]
        E2["model.predict<br/>GNN and MLP"]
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

1. `_load_dma_model` reads each `.inp` file and calls `network.extract_dma`, which removes the pump, the tank and the third PRV, so only Area A is left. The demand patterns are cut to the first day, which makes the real model about 100 times faster to simulate. The results are `outputs/network/dma.inp` and `dma_real.inp`.
2. `network.build_dma` lists the 657 junctions, the 762 pipes, the 29 sensors and the two inlets (PRV-1 and PRV-2) and saves them in `dma.json`.
3. `network.build_zones` splits the DMA into K zones for K = 1 and K = 5 (`zones_K1.json`, `zones_K5.json`). It finds groups of junctions with the Louvain algorithm and joins them into zones, from the farthest from the inlets to the nearest, so that every closure leaves the rest connected to an inlet.
4. `simulate.Simulator.run` simulates each campaign without a leak and with nominal demands. These are the values subtracted from the measurements later (`nominal_K1.npz`, `nominal_K5.npz`).
5. The junctions are split at random into training, validation and test sets (`split.npz`), and `evaluate.figure` draws the zones (`zones_K5.pdf`).

### 2. `generate`

Function `gen` in `cli.py`, which calls `simulate.generate`.

1. `simulate.generate` starts one worker per CPU core. Each worker creates a `simulate.Simulator`, which keeps the network in memory.
2. For each campaign, `simulate._campaign` draws a leak junction and size, a global demand factor and one factor per junction, and the measurement noise, all from a seed based on the campaign number.
3. `Simulator.run` changes the model, adds the leak as an emitter and the pipe closures as timed controls, runs EPANET 2.2 with pressure-driven demand, and restores the model. This is done for K = 1 and K = 5 with the same random values.
4. The 10 000 campaigns on the nominal model go to `outputs/data/main.npz`. Then 1 500 campaigns are simulated on the real network, with leaks only at test junctions, and go to `outputs/data/real.npz`.

### 3. `train`

Function `train` in `cli.py`.

1. `_subset` and `model.residuals` select the training and validation campaigns and subtract the leak-free values.
2. `model.Features` builds the inputs: the elevation, sensor flag, isolation step and distances of each junction, the pressure and flow residuals, and the length and diameter of each pipe.
3. `model.train` builds the model with `model.make_model` (a `model.GNN` with `model.GINE` layers and a virtual node, or an MLP) and trains it until the validation loss stops improving.
4. The four models (GNN and MLP, K = 1 and K = 5) are saved in `outputs/models/`.

### 4. `evaluate`

Function `evaluate` in `cli.py`.

1. `evaluate.fit_tau` chooses the step-testing threshold on the validation set, and `evaluate.step_test` gives the step-testing scores.
2. `model.predict` gives the GNN and MLP scores.
3. `evaluate.metrics` computes the length of pipe inspected before the leak is found, the top-10 accuracy and the zone accuracy. This is done on the simulated test campaigns and on the real network.
4. `evaluate.table` writes `outputs/results.md` and `outputs/results.json`.

## Files

| File | Paper section | Main functions |
|---|---|---|
| `src/leakaboo/network.py` | III-B, III-C | `extract_dma`, `build_dma`, `build_zones` |
| `src/leakaboo/simulate.py` | III-D, III-E | `Simulator.run`, `generate` |
| `src/leakaboo/model.py` | III-F | `residuals`, `Features`, `GNN`, `train`, `predict` |
| `src/leakaboo/evaluate.py` | III-G, III-H | `step_test`, `metrics`, `figure` |
| `src/leakaboo/cli.py` | III-I | `prepare`, `gen`, `train`, `evaluate` |
| `tests/test_pipeline.py` | | tests on a small synthetic network |

## Outputs

```
outputs/
├── network/   dma.inp, dma_real.inp, dma.json, zones_K*.json, nominal_K*.npz, split.npz, zones_K5.pdf
├── data/      main.npz, real.npz
├── models/    gnn_K1.pt, gnn_K5.pt, mlp_K1.pt, mlp_K5.pt
├── results.md
└── results.json
```

## Literature search

The query used in Scopus to check that no previous study combines step testing with machine learning:

```
TITLE-ABS-KEY(("step test*" OR "valve operation*" OR "valve closure*" OR "valve manipulation" OR "active leak*" OR "active fault") AND leak* AND (locali* OR isolat*) AND ("neural network*" OR "machine learning" OR "deep learning" OR graph* OR "data-driven" OR classif* OR "artificial intelligence"))
```
