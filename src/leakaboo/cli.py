"""Command line interface. Run ``python -m leakaboo --help``."""
from __future__ import annotations

import argparse
import json
import logging

from .config import load_config, out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="leakaboo")
    ap.add_argument("--config", default=None, help="YAML file (default config/default.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare", help="extract the DMA, build the zones, nominal runs and signatures")
    g = sub.add_parser("generate", help="simulate the campaigns")
    g.add_argument("--scenario", default=None, help="robustness scenario name (default: main dataset)")
    g.add_argument("--all-scenarios", action="store_true")
    g.add_argument("-n", type=int, default=None, help="number of campaigns (overrides the config)")
    sub.add_parser("splits", help="node and campaign splits of the main dataset")
    t = sub.add_parser("train", help="train a GNN or MLP")
    t.add_argument("--model", choices=["gnn", "mlp"], default="gnn")
    t.add_argument("--K", type=int, default=None)
    t.add_argument("--split", choices=["node", "campaign"], default="node")
    t.add_argument("--seed", type=int, default=None, help="default: all seeds in the config")
    t.add_argument("--epochs", type=int, default=None)
    b = sub.add_parser("baselines", help="evaluate the baselines on the test set")
    b.add_argument("--K", type=int, default=None)
    b.add_argument("--split", choices=["node", "campaign"], default="node")
    r = sub.add_parser("robustness", help="evaluate trained models and baselines on a scenario")
    r.add_argument("--scenario", default=None, help="default: all generated scenarios")
    r.add_argument("--K", type=int, default=None)
    r.add_argument("--split", choices=["node", "campaign"], default="node")
    sub.add_parser("report", help="collect all results into outputs/results.md")
    sub.add_parser("figure", help="draw the DMA with the zones (outputs/figures)")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("wntr").setLevel(logging.ERROR)
    cfg = load_config(a.config)
    K = getattr(a, "K", None) or cfg["zones"]["K_main"]

    if a.cmd == "prepare":
        from .dataset import nominal_and_signatures, prepare
        info = prepare(cfg)
        print(json.dumps(info, indent=2))
        nominal_and_signatures(cfg)
    elif a.cmd == "generate":
        from .dataset import generate
        names = list(cfg["robustness"]["scenarios"]) if a.all_scenarios else [a.scenario]
        for name in names:
            generate(cfg, name, a.n)
    elif a.cmd == "splits":
        from .dataset import make_splits
        s = make_splits(cfg)
        print({k: len(v) for k, v in s.items()})
    elif a.cmd == "train":
        from .experiments import train
        seeds = [a.seed] if a.seed is not None else cfg["training"]["seeds"]
        for seed in seeds:
            m = train(cfg, a.model, K, a.split, seed, a.epochs)
            print(json.dumps(m["test"]["all"], indent=2))
    elif a.cmd == "baselines":
        from .experiments import run_baselines
        res = run_baselines(cfg, K, a.split)
        print(json.dumps({k: v["all"] for k, v in res.items() if not k.startswith("_")}, indent=2))
    elif a.cmd == "robustness":
        from .experiments import evaluate_scenario
        names = [a.scenario] if a.scenario else [
            p.name for p in out_dir(cfg, "data").iterdir()
            if p.name != "main" and (p / "campaigns.npz").exists()]
        for name in names:
            res = evaluate_scenario(cfg, name, K, a.split, cfg["training"]["seeds"])
            print(name, json.dumps({k: v["all"]["inspect_pct_median"] for k, v in res.items()}))
    elif a.cmd == "report":
        from .report import report
        print(report(cfg))
    elif a.cmd == "figure":
        from .report import figure
        print(figure(cfg))


if __name__ == "__main__":
    main()
