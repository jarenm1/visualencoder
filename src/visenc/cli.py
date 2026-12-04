import argparse
from pathlib import Path

from . import deploy, distill, evaluate, real


def _run_data(args: argparse.Namespace) -> None:
    from .data import generate

    generate(
        args.scene,
        args.out,
        args.seed,
        args.count,
        args.width,
        args.height,
        args.random_views,
        args.novel_views,
        args.workers,
        tuple(args.exclude_region) if args.exclude_region else None,
    )


def _run_rescore(args: argparse.Namespace) -> None:
    print(evaluate.rescore(args.report))


def _run_uavid(args: argparse.Namespace) -> None:
    real.prepare(args.out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="visenc")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="render a dataset split from the city scene")
    data.add_argument("--scene", type=Path, default=Path("assets/city"), help="output of scene/build_city.py")
    data.add_argument("--out", type=Path, required=True, help="new split directory")
    data.add_argument("--seed", type=int, required=True, help="pose/appearance seed; use distinct seeds per split")
    data.add_argument("--count", type=int, required=True)
    data.add_argument("--width", type=int, default=320)
    data.add_argument("--height", type=int, default=240)
    data.add_argument("--random-views", type=int, default=2, help="random appearances per pose (plus canonical)")
    data.add_argument(
        "--novel-views",
        type=int,
        default=0,
        help="eval-only appearances: held-out textures and out-of-range lighting; never for training data",
    )
    data.add_argument("--workers", type=int, default=8, help="parallel renderer processes")
    data.add_argument(
        "--exclude-region",
        type=float,
        nargs=4,
        metavar=("X0", "Z0", "X1", "Z1"),
        help="world rectangle no pose may fall in (spatial holdout)",
    )
    data.set_defaults(handler=_run_data)

    distill_parser = sub.add_parser("distill", help="distil a frozen teacher encoder into a ViT student")
    distill.add_args(distill_parser)
    distill_parser.set_defaults(handler=distill.train)

    eval_parser = sub.add_parser("eval", help="probe frozen encoders against simulator ground truth")
    evaluate.add_args(eval_parser)
    eval_parser.set_defaults(handler=evaluate.run)

    deploy_parser = sub.add_parser(
        "deploy", help="export ONNX (FP16) and ModelOpt INT8 ONNX for TensorRT on Jetson"
    )
    deploy.add_args(deploy_parser)
    deploy_parser.set_defaults(handler=deploy.run)

    rescore = sub.add_parser("rescore", help="regenerate report.md from a saved report.json")
    rescore.add_argument("report", type=Path, help="path to report.json")
    rescore.set_defaults(handler=_run_rescore)

    uavid = sub.add_parser("uavid", help="download and prepare UAVid real drone frames for sim-to-real eval")
    uavid.add_argument("--out", type=Path, default=Path("data/uavid"))
    uavid.set_defaults(handler=_run_uavid)

    real_eval_parser = sub.add_parser("real-eval", help="sim->real and real->real segmentation probes on UAVid")
    real.add_args(real_eval_parser)
    real_eval_parser.set_defaults(handler=real.run)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
