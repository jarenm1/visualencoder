# visualencoder

To make compact drone vision less sensitive to lighting and materials, this project distills a 300M-parameter teacher into a 22M student. Two renders of the same scene and camera pose share an averaged teacher target. Compared with standard distillation, this raises segmentation mIoU from 0.788 to 0.821 under novel simulated appearances without a clear gain on real UAVid images. Adding unlabelled UAVid training RGB raises car-patch average precision from 0.622 to 0.703 while preserving most of the simulated gain. Simulation robustness and real transfer need separate tests.

## Important files

| Path | Description |
|---|---|
| [`report.pdf`](report.pdf), [`report/report.typ`](report/report.typ) | Main report (compiled PDF and Typst source) |
| [`report/supplement.typ`](report/supplement.typ) | Supplementary ablations, precision export, and extra results |
| [`flake.nix`](flake.nix), [`pyproject.toml`](pyproject.toml) | Nix dev shell and Python/PyTorch environment |
| [`scene/fetch_assets.sh`](scene/fetch_assets.sh), [`scene/build_city.py`](scene/build_city.py) | Asset fetch and Blender city builder |
| [`src/visenc/cli.py`](src/visenc/cli.py) | `visenc` CLI entrypoint (`data`, `distill`, `eval`, `real-eval`, `deploy`) |
| [`src/visenc/city.py`](src/visenc/city.py), [`src/visenc/data.py`](src/visenc/data.py) | Raylib paired-appearance renderer and dataset generator |
| [`src/visenc/distill.py`](src/visenc/distill.py), [`src/visenc/models.py`](src/visenc/models.py) | Paired/standard ViT distillation and encoder wrappers |
| [`src/visenc/evaluate.py`](src/visenc/evaluate.py) | Frozen linear probes (pose, depth, semantics, retrieval) |
| [`src/visenc/real.py`](src/visenc/real.py) | UAVid preparation and real-imagery evaluation |
| [`src/visenc/geometry.py`](src/visenc/geometry.py), [`src/visenc/experiments.py`](src/visenc/experiments.py) | Multi-layout and unlabelled-real follow-up studies |
| [`src/visenc/deploy.py`](src/visenc/deploy.py) | ONNX FP16 and ModelOpt SmoothQuant INT8 export for TensorRT |
| [`scripts/baselines.sh`](scripts/baselines.sh) | End-to-end baseline and evaluation sweep |
| [`sim/`](sim/) ([`sim/README.md`](sim/README.md), [`sim/python/README.md`](sim/python/README.md)) | GPU-owned Vulkan/CUDA quadrotor simulator, RL ([`sim/python/train.py`](sim/python/train.py)), and encoder gate ([`sim/python/encoder_gate.py`](sim/python/encoder_gate.py)) |

## Attribution

City assets and textures use CC0 Kenney kits and Poly Haven textures; LingBot-Vision is Apache-2.0 and DINOv3 is under the DINOv3 licence. UAVid-derived figures in `report/figures/` use [UAVid](https://uavid.nl/) imagery (Lyu et al., 2020) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
