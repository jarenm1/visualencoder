"""Report figure: sim-trained segmentation probes applied to real UAVid frames.

    python scripts/fig_real.py   ->  report/figures/real.png

Each encoder's per-patch segmentation probe is fit on simulator renders only (canonical view, as in
`visenc real-eval`) and applied unchanged to UAVid val frames. Black = classes with no simulator
counterpart (human, clutter) in the ground truth.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from visenc import explore as X
from visenc.data import Split
from visenc.real import EVAL_CLASSES, IGNORE, select_sim_fit_indices

FRAMES = [0, 30, 60]
ENCODERS = {
    "LingBot ViT-S": "lingbot:small",
    "LingBot ViT-L (teacher)": "lingbot:large",
    "Ours: distillation": "run:runs/baseline",
    "Ours: + consistency": "run:runs/mean",
}
PATCH_GRID = (15, 20)  # patches per UAVid frame (rows, columns)
PATCH_PX = 16  # upsampled size of one patch in the figure
FIT_POSES = 1200  # sim poses used to fit each probe
FIGURE_SCALE = 1.6
FIGURE_DPI = 170

rgb = np.load("data/uavid/val_rgb.npy")[FRAMES]
frac = np.load("data/uavid/val_frac.npy")[FRAMES]
truth = frac.argmax(-1).reshape(-1, *PATCH_GRID)
palette = np.vstack([X.PALETTE, [[0, 0, 0]]]).astype(np.uint8)  # IGNORE (7) drawn black

sim = Split(Path("data/eval-v2"))
fit = select_sim_fit_indices(sim, FIT_POSES)

preds = {}
for name, spec in ENCODERS.items():
    enc = X.Encoder(spec)
    probe = X.DenseProbes(enc, sim, fit).semantic
    p = enc(rgb).patches
    out = probe(p.reshape(-1, p.shape[-1])).reshape(*p.shape[:3], -1).cpu().numpy()
    preds[name] = np.asarray(EVAL_CLASSES)[out[..., EVAL_CLASSES].argmax(-1)]
    enc.release()


def upsample_labels(labels: np.ndarray) -> np.ndarray:
    return palette[labels].repeat(PATCH_PX, 0).repeat(PATCH_PX, 1)


rows = [[rgb[i], upsample_labels(truth[i]), *(upsample_labels(preds[n][i]) for n in ENCODERS)]
        for i in range(len(FRAMES))]
fig = X.grid(rows, [f"frame {k}" for k in range(1, len(FRAMES) + 1)],
             ["real image", "ground truth", *ENCODERS], scale=FIGURE_SCALE)
fig.savefig("report/figures/real.png", dpi=FIGURE_DPI, bbox_inches="tight")
print("wrote report/figures/real.png; ignore class id", IGNORE)
