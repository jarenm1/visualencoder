"""Environment construction for each split, from parsed arguments."""
from __future__ import annotations

from .cities import CityPool
from .native import CudaEnv
from .protocol import TRAIN_STYLE, VALIDATION_STYLE


def open_env(args, n, seed, style):
    """The training split simulates ``--city`` plus any ``--train-cities`` (a CityPool). Validation
    uses ``--validation-catalog-size`` (or, with train cities, the per-city catalogue) so its goal
    table fits beside training; the final test keeps the full catalogue."""
    start = getattr(args, "start_distance", None)
    start = tuple(start) if start else None
    cities = getattr(args, "train_cities", None)
    if style == TRAIN_STYLE and cities:
        return CityPool(args.library, n, seed, args.width, args.height, style, args.control,
                        (args.city, *cities), start_distance=start, catalog_size=args.city_catalog_size)
    catalog = None
    if style == VALIDATION_STYLE:
        catalog = getattr(args, "validation_catalog_size", None) or (args.city_catalog_size if cities else None)
    return CudaEnv(args.library, n, seed, args.width, args.height, style, args.control, args.city,
                   start_distance=start, catalog_size=catalog)


def open_env_checkpoint(args, metadata, seed, style):
    """Evaluation env for a checkpoint: its image size and control mode, and its training start
    distances unless ``--start-distance`` overrides them."""
    start = getattr(args, "start_distance", None) or metadata.get("start_distance")
    return CudaEnv(args.library, args.eval_envs, seed, metadata["width"], metadata["height"], style,
                   metadata["control_mode"], args.city, start_distance=tuple(start) if start else None)
