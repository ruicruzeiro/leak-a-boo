# Leak-a-Boo

Code for the paper *Leak-a-Boo: Finding Where Leaks Hide with Graph Neural Networks and Simulated Step Testing*.

A graph neural network (GNN) is trained on simulated step-testing campaigns to rank the junctions of a district metered area (DMA) by their probability of being the leak location. It uses the inlet flow and the sensor pressure residuals recorded after each valve closure. The GNN is compared with step testing alone, a sensor-based heuristic, a model-based correlation method and a multilayer perceptron (MLP).

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/<user>/leak-a-boo.git
cd leak-a-boo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

The method needs an EPANET model of the network. The experiments use L-Town from the Battle of the Leakage Detection and Isolation Methods (BattLeDIM). Download `L-TOWN.inp` from the BattLeDIM record on Zenodo (https://zenodo.org/records/4017659) and place it in `data/`. The file is not included in this repository.

For the robustness test with a different "real" network, also download `L-TOWN_Real.inp`, place it in `data/` and uncomment the `real_model` scenario in `config/default.yaml`.

## Running the experiments

All parameters are in `config/default.yaml`. Every command accepts `--config other.yaml`.

```bash
python -m leakaboo prepare                 # DMA, zones for every K, nominal runs, leak signatures
python -m leakaboo figure                  # outputs/figures/dma_zones_K5.pdf
python -m leakaboo generate                # 10 000 campaigns for K = 1, 3, 5, 7
python -m leakaboo splits                  # node split and campaign split
python -m leakaboo generate --all-scenarios   # robustness test sets

for split in node campaign; do
  for K in 1 3 5 7; do
    python -m leakaboo baselines --K $K --split $split
    python -m leakaboo train --model gnn --K $K --split $split
    python -m leakaboo train --model mlp --K $K --split $split
  done
  python -m leakaboo robustness --split $split
done

python -m leakaboo report                  # outputs/results.md
```

`run_all.sh` runs the whole sequence. Generation is resumable: campaigns are saved in chunks and existing chunks are skipped.

## What each part does

| Paper section | Module |
|---|---|
| III-A Problem formulation, residuals | `features.residuals` |
| III-B Benchmark network, DMA extraction | `network.py` |
| III-C Design of the step test (Louvain + merging) | `zones.py` |
| III-D Simulation of a campaign (PDD, emitter, uncertainty, noise) | `simulation.py` |
| III-E Dataset, splits | `dataset.py` |
| III-F GNN (GINE layers, virtual node) and MLP | `models.py`, `features.FeatureBuilder` |
| III-G Baselines | `baselines.py` |
| III-H Metrics (inspection length, top-k, zone accuracy, distance) | `metrics.py` |
| III-I Experiments | `experiments.py`, `cli.py` |

## Outputs

Everything is written to `outputs/` (set by `paths.out_dir`):

- `network/` contains the DMA model (`dma.inp`), its description (`dma.json`, `summary.json`), the zones for each K, the nominal runs and the leak signatures.
- `data/<scenario>/campaigns.npz` contains the clean and noisy measurements for each K, the leak node, the emitter coefficient and the leak flow at the start of the campaign.
- `runs/` holds one folder per trained model or baseline, with `metrics.json`.
- `robustness/` holds the results on each robustness scenario.
- `results.md` collects all the tables.

## Runtime

On a laptop CPU, one campaign takes about 0.1 s per value of K, so the main dataset (10 000 campaigns, four values of K) takes about 1 hour on 2 cores and proportionally less on more cores. Training the GNN takes about 1 to 2 minutes per epoch on a CPU for 7 000 training campaigns. A GPU or Apple MPS is used automatically when available.

## Tests

```bash
pytest
```

The tests build a small synthetic network with the same structure as L-Town (two PRV inlets, an area behind a third PRV, and an area behind a pump and a tank).

## Literature search

The query used in Scopus to check that no previous study combines step testing with machine learning:

```
TITLE-ABS-KEY(("step test*" OR "valve operation*" OR "valve closure*" OR "valve manipulation" OR "active leak*" OR "active fault") AND leak* AND (locali* OR isolat*) AND ("neural network*" OR "machine learning" OR "deep learning" OR graph* OR "data-driven" OR classif* OR "artificial intelligence"))
```

## License

TODO
