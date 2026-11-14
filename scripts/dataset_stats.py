"""Print the dataset statistics reported in Section III-E (run after generate_dataset.py)."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = np.load(os.path.join(ROOT, "data/processed/campaigns.npz"))
meta = json.load(open(os.path.join(ROOT, "data/processed/meta.json")))

q, ql = d["q"], d["q_leak"]
background = q[:, 0] - ql[:, 0]
share = 100 * ql[:, 0] / q[:, 0]
print(f"Campaigns: {len(q)}  (failed: {meta['n_failed']})")
print(f"Split train/val/test: {np.bincount(d['split'], minlength=3).tolist()}")
print(f"Leak at campaign start (L/s): min {ql[:, 0].min():.2f}  median {np.median(ql[:, 0]):.2f}  "
      f"max {ql[:, 0].max():.2f}")
print(f"Night inflow without leak (L/s): mean {background.mean():.2f}  "
      f"[5-95%: {np.percentile(background, 5):.2f}-{np.percentile(background, 95):.2f}]")
print(f"Leak share of inflow (%): min {share.min():.1f}  median {np.median(share):.1f}  "
      f"max {share.max():.1f}")
print(f"Campaigns per node: mean {len(q) / len(meta['junctions']):.1f}  "
      f"min {np.bincount(d['leak_idx'], minlength=len(meta['junctions'])).min()}")
print(f"Campaigns per zone: {np.bincount(d['leak_zone']).tolist()}")
print(f"Negative pressures: {(d['p'] < 0).sum()}  (noisy: {(d['p_noisy'] < 0).sum()})")
