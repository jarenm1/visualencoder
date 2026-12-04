"""Command-line entry point for sim_rl: argument parsing and dispatch. Each subcommand's logic lives
in its own module; this file owns the shared flags and the subcommand-to-handler table."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .artifacts import DEFAULT_LIBRARY, ROOT
from .cohorts import run as run_cohorts
from .counting import count_eval_command
from .diagnostics import run_benchmark, run_memory_check, run_profile, run_verify_trace
from .eval_runs import run_eval, run_eval_hard, run_probe, run_verify
from .features import ARMS, GOALS, PRECISIONS
from .curriculum import MODES as CURRICULUM_MODES
from .mine import run as run_mine
from .native import ABI_VERSION, CONTROL_MODES, DEFAULT_CITY, TASK
from .perception import perception_command
from .ppo import Config
from .protocol import MIN_EPISODES
from .train_loop import run_training

DEFAULTS = Config()
DEFAULT_ENCODERS = "pretrained,baseline,mean"


def _run_cohorts(args, started):
    run_cohorts(args)


def _run_mine(args, started):
    run_mine(args)


def _run_post_train(args, started):
    from .posttrain import post_train  # noqa: PLC0415 (torchvision/transformers stack; loaded on use)
    post_train(args)


def _run_refine(args, started):
    from .refine import refine  # noqa: PLC0415 (torchvision/transformers stack; loaded on use)
    refine(args)


def _run_confusion_probe(args, started):
    from .posttrain import confusion_probe  # noqa: PLC0415 (torchvision/transformers stack; loaded on use)
    confusion_probe(args)


def add_native(parser):
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--city", type=Path, default=DEFAULT_CITY)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)


def add_control(parser):
    parser.add_argument("--control", choices=tuple(CONTROL_MODES), default="velocity",
                        help="action interface: velocity (default, PX4 offboard style) or rates")


def add_precision(parser):
    parser.add_argument("--encoder-precision", choices=PRECISIONS, default="fp16",
                        help="frozen-encoder inference: fp16 (TensorRT engine, default) or bf16 (torch.compile; "
                             "the numerics of pre-TensorRT checkpoints). Evaluation reads it from the checkpoint.")


def add_learner(parser):
    parser.add_argument("--encoder", default="mean", help=f"arm: {', '.join(ARMS)} or run:<dir>")
    parser.add_argument("--goal", choices=GOALS, default="patch",
                        help="patch/global: goal crop embedding; waypoint: onboard hint offset plus obstacle depth (no crop)")
    add_precision(parser)
    parser.add_argument("--memory-heads", type=Path,
                        help="encoder-matched perception heads; spatial memory for image goals, depth only for waypoints")
    parser.add_argument("--depth-view", action="store_true",
                        help="with --memory-heads: the actor also reads the heads' nearest predicted depth "
                             "over a 3x5 image grid (obstacle view)")
    parser.add_argument("--teacher-target", action="store_true",
                        help="privileged teacher: the visual actor also reads the true target offset and box "
                             "distance (it still flies by camera; for distillation and diagnosis)")
    parser.add_argument("--mask-confusion", action="store_true",
                        help="give goal steps whose saliency peak is a same-class look-alike zero weight in "
                             "the policy and value losses (an encoder error, not a flight error)")
    parser.add_argument("--replay-fraction", type=float, default=DEFAULTS.replay_fraction,
                        help="share of environments whose next episode is replayed from the catalog entries the "
                             "pilot fails most (levels.py), among those --verifier marks solvable")
    parser.add_argument("--verifier", type=Path,
                        help="train.py verify output for this training catalogue (seed, start distance, size)")
    parser.add_argument("--category-goal-fraction", type=float, default=DEFAULTS.category_goal_fraction,
                        help="share of goal episodes that start from another same-type object's reference "
                             "(category goal) until the refresh sees the actual target (category.py)")
    parser.add_argument("--explore-fraction", type=float, default=DEFAULTS.explore_fraction,
                        help="fraction of training episodes given the explore command (coverage reward) "
                             "instead of the goal; > 0 makes the policy command-conditioned")
    parser.add_argument("--init-from", type=Path,
                        help="warm-start from this checkpoint's weights (same encoder; new command lanes start at zero)")
    parser.add_argument("--train-cities", type=Path, nargs="*", default=[],
                        help="more city directories (scene/build_city.py) trained alongside --city; "
                             "--num-envs splits evenly. Validation and test stay on --city's held-out districts")
    parser.add_argument("--city-catalog-size", type=int, default=16384,
                        help="episode catalogue per city with --train-cities (each city's goal table is "
                             "catalogue x goal_dim bf16; 65536 is 2.3 GiB)")
    parser.add_argument("--validation-catalog-size", type=int,
                        help="validation episode catalogue (default: the native 65536; a 16384 one saves 1.7 GiB)")
    parser.add_argument("--curriculum", choices=CURRICULUM_MODES, default="adaptive")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--no-gps-fraction", type=float, default=DEFAULTS.no_gps_fraction,
                        help="probability that a training episode has no target hint (GPS denied)")
    parser.add_argument("--coarse-hint-fraction", type=float, default=DEFAULTS.coarse_hint_fraction,
                        help="share of hinted episodes whose hint is coarse (10-40 m radius)")
    parser.add_argument("--wrong-hint-fraction", type=float, default=DEFAULTS.wrong_hint_fraction,
                        help="share of hinted episodes whose hint is 30-80 m off while claiming 1-5 m")
    parser.add_argument("--aux-coefficient", type=float, default=DEFAULTS.aux_coefficient,
                        help="weight of the visibility + localization auxiliary loss (visual arms)")
    parser.add_argument("--appearance", type=float, default=DEFAULTS.appearance,
                        help="randomized appearance strength during training (0 = plain render)")
    parser.add_argument("--goal-refresh-steps", type=int, default=DEFAULTS.goal_refresh_steps,
                        help="refresh the goal from a visible simulator target box every N control steps "
                             "(0 = fixed reference); no scripted actions")
    parser.add_argument("--start-distance", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="start box-distance range in metres for training, validation and test "
                             "(default: the native 8-30 m)")
    parser.add_argument("--total-steps", type=int, default=DEFAULTS.total_steps)
    parser.add_argument("--rollout-steps", type=int, default=DEFAULTS.rollout_steps)
    parser.add_argument("--sequence-length", type=int, default=DEFAULTS.sequence_length)
    parser.add_argument("--epochs", type=int, default=DEFAULTS.epochs)
    parser.add_argument("--minibatch-sequences", type=int, default=DEFAULTS.minibatch_sequences)
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS.learning_rate)
    parser.add_argument("--gamma", type=float, default=DEFAULTS.gamma)
    parser.add_argument("--gae-lambda", type=float, default=DEFAULTS.gae_lambda)
    parser.add_argument("--clip", type=float, default=DEFAULTS.clip)
    parser.add_argument("--entropy", type=float, default=DEFAULTS.entropy)
    parser.add_argument("--value-coefficient", type=float, default=DEFAULTS.value_coefficient)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULTS.max_grad_norm)


def _add_train_command(commands):
    train = commands.add_parser("train")
    add_native(train)
    add_control(train)
    add_learner(train)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--eval-envs", type=int, default=384)
    train.add_argument("--validation-every", type=int, default=1_000_000)
    train.add_argument("--wall-seconds", type=float, default=3600,
                       help="wall budget in seconds; 0 trains to --total-steps without a time cutoff")
    train.add_argument("--final-reserve-seconds", type=float, default=300)
    train.add_argument("--patience", type=int, default=0,
                       help="stop after this many validations without a new best (0: never)")
    train.set_defaults(handler=run_training)


def _add_eval_and_mining_commands(commands):
    evaluation = commands.add_parser("eval")
    add_native(evaluation)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--split", choices=("validation", "test"), default="test")
    evaluation.add_argument("--eval-envs", type=int, default=384)
    evaluation.add_argument("--start-distance", type=float, nargs=2, metavar=("MIN", "MAX"),
                            help="start distance range (default: the checkpoint's training range)")
    evaluation.add_argument("--out", type=Path)
    evaluation.set_defaults(handler=run_eval)

    hard = commands.add_parser("eval-hard", help="held-out hard set on verified-solvable test episodes")
    add_native(hard)
    hard.add_argument("--checkpoint", type=Path)
    hard.add_argument("--heuristic", choices=("gps", "hover", "random"),
                      help="a blind baseline instead of a checkpoint (gps flies straight at the hint)")
    hard.add_argument("--verifier", type=Path, required=True, help="train.py verify --split test output")
    hard.add_argument("--eval-envs", type=int, default=256, help="episodes per cohort")
    hard.add_argument("--goal-refresh-steps", type=int, help="default: the checkpoint's")
    hard.add_argument("--out", type=Path, required=True)
    hard.set_defaults(handler=run_eval_hard)

    mine = commands.add_parser("mine", help="mine perception failures of a frozen visual policy")
    add_native(mine)
    mine.add_argument("--checkpoint", type=Path, required=True)
    mine.add_argument("--allow-task-transfer", action="store_true",
                      help="mine with an older-task visual policy (perception only; observation contract checked)")
    mine.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=["train", "validation", "test"])
    mine.add_argument("--num-envs", type=int, default=256)
    mine.add_argument("--rounds", type=int, default=2, help="fresh resets per split")
    mine.add_argument("--horizons", type=int, default=2, help="episode horizons flown per round")
    mine.add_argument("--stride", type=int, default=15, help="control steps between labelled samples")
    mine.add_argument("--normal-rate", type=float, default=0.1, help="fraction of correct samples kept")
    mine.add_argument("--appearance", type=float, default=1.0)
    mine.add_argument("--out", type=Path, required=True)
    mine.set_defaults(handler=_run_mine)

    post = commands.add_parser("post-train", help="fine-tune a distilled student + policy saliency head on mined failures")
    post.add_argument("--base", type=Path, default=ROOT / "runs/mean", help="`visenc distill` run directory")
    post.add_argument("--policy", type=Path, required=True, help="policy checkpoint whose saliency head initializes")
    post.add_argument("--allow-task-transfer", action="store_true")
    post.add_argument("--mined", type=Path, required=True, help="mine output holding train/")
    post.add_argument("--held-out", type=Path, required=True, help="mine output holding validation/")
    post.add_argument("--teacher", default="lingbot:large")
    post.add_argument("--real", type=Path, default=ROOT / "data/uavid/train_rgb.npy",
                      help="unlabelled real frames for the teacher anchor (UAVid train; val stays held out)")
    post.add_argument("--sim", type=Path, default=ROOT / "data/train-v2/rgb_random1.npy")
    post.add_argument("--train-blocks", type=int, default=4)
    post.add_argument("--steps", type=int, default=3000)
    post.add_argument("--batch-size", type=int, default=32)
    post.add_argument("--real-batch", type=int, default=8)
    post.add_argument("--sim-batch", type=int, default=8)
    post.add_argument("--lr", type=float, default=2e-5)
    post.add_argument("--head-lr", type=float, default=3e-4)
    post.add_argument("--warmup", type=int, default=200)
    post.add_argument("--anchor-weight", type=float, default=1.0)
    post.add_argument("--validate-every", type=int, default=500)
    post.add_argument("--seed", type=int, default=0)
    post.add_argument("--out", type=Path, required=True)
    post.set_defaults(handler=_run_post_train)

    refine = commands.add_parser("refine", help="feature-level encoder post-training on mined drone frames "
                                 "(hard-example distillation + instance contrast, real/sim anchors; no task head)")
    refine.add_argument("--base", type=Path, default=ROOT / "runs/mean", help="`visenc distill` run directory")
    refine.add_argument("--mined", type=Path, required=True, help="mined split directory with patch_object.npy")
    refine.add_argument("--teacher", default="lingbot:large")
    refine.add_argument("--real", type=Path, default=ROOT / "data/uavid/train_rgb.npy")
    refine.add_argument("--sim-views", type=Path, nargs="+",
                        default=[ROOT / "data/train-v2/rgb_random1.npy", ROOT / "data/train-v2/rgb_random2.npy"],
                        help="appearance views of the same simulator poses; their teacher-mean is the anchor target")
    refine.add_argument("--train-blocks", type=int, default=4)
    refine.add_argument("--steps", type=int, default=3000)
    refine.add_argument("--pairs", type=int, default=16, help="same-flight frame pairs per step (2x frames)")
    refine.add_argument("--real-batch", type=int, default=16)
    refine.add_argument("--sim-batch", type=int, default=8)
    refine.add_argument("--real-weight", type=float, default=2.0, help="weight of the real-frame anchor")
    refine.add_argument("--hard-weight", type=float, default=1.0, help="weight of hard distillation on drone frames")
    refine.add_argument("--contrast-weight", type=float, default=0.5)
    refine.add_argument("--temperature", type=float, default=0.1)
    refine.add_argument("--lr", type=float, default=2e-5)
    refine.add_argument("--head-lr", type=float, default=3e-4)
    refine.add_argument("--warmup", type=int, default=200)
    refine.add_argument("--seed", type=int, default=0)
    refine.add_argument("--out", type=Path, required=True)
    refine.set_defaults(handler=_run_refine)

    confusion = commands.add_parser("confusion-probe", help="fresh saliency head per frozen encoder on mined frames")
    confusion.add_argument("--encoders", nargs="+", required=True, help="visenc encoder specs, e.g. run:runs/mean")
    confusion.add_argument("--mined", type=Path, required=True)
    confusion.add_argument("--held-out", type=Path, required=True, help="mine output holding test/")
    confusion.add_argument("--heads", nargs="+", choices=("global", "patch"), default=["global", "patch"],
                           help="global: goal vector (policy head); patch: patch-by-patch goal matching")
    confusion.add_argument("--train-frames", type=int, default=8192)
    confusion.add_argument("--epochs", type=int, default=20)
    confusion.add_argument("--batch-size", type=int, default=128)
    confusion.add_argument("--learning-rate", type=float, default=1e-3)
    confusion.add_argument("--seed", type=int, default=0)
    confusion.add_argument("--out", type=Path, required=True)
    confusion.add_argument("--samples", type=Path,
                           help="also save per-frame held-out outcomes per encoder and head (encoder gate)")
    confusion.set_defaults(handler=_run_confusion_probe)


def _add_diagnostic_commands(commands):
    perception = commands.add_parser("perception", help="per-patch depth and class heads on frozen encoders")
    add_native(perception)
    add_precision(perception)
    perception.add_argument("--encoders", nargs="+", default=["mean"], help=f"arms: {', '.join(ARMS)} or run:<dir>")
    perception.add_argument("--num-envs", type=int, default=64)
    perception.add_argument("--train-frames", type=int, default=12288)
    perception.add_argument("--test-frames", type=int, default=3072)
    perception.add_argument("--stride", type=int, default=15, help="control steps between kept frames")
    perception.add_argument("--start-distance", type=float, nargs=2, default=[8.0, 60.0], metavar=("MIN", "MAX"))
    perception.add_argument("--appearance", type=float, default=1.0)
    perception.add_argument("--epochs", type=int, default=8)
    perception.add_argument("--batch-size", type=int, default=64)
    perception.add_argument("--learning-rate", type=float, default=2e-3)
    perception.add_argument("--out", type=Path, required=True)
    perception.set_defaults(handler=perception_command)

    counting = commands.add_parser("count-eval", help="count cars seen on exploratory flights (perception + memory)")
    add_native(counting)
    add_precision(counting)
    counting.add_argument("--encoder", default="mean")
    counting.add_argument("--heads", type=Path, required=True, help="perception heads for --encoder")
    counting.add_argument("--num-envs", type=int, default=64)
    counting.add_argument("--rounds", type=int, default=4, help="flights per environment (fresh resets)")
    counting.add_argument("--steps", type=int, default=600, help="control steps per flight (30 per second)")
    counting.add_argument("--start-distance", type=float, nargs=2, default=[8.0, 60.0], metavar=("MIN", "MAX"))
    counting.add_argument("--appearance", type=float, default=1.0)
    counting.add_argument("--out", type=Path, required=True)
    counting.set_defaults(handler=count_eval_command)

    verifier = commands.add_parser("verify", help="label catalog entries solvable (geometric verifier)")
    add_native(verifier)
    verifier.add_argument("--split", choices=("train", "validation", "test"), default="train")
    verifier.add_argument("--start-distance", type=float, nargs=2, default=[8.0, 60.0], metavar=("MIN", "MAX"))
    verifier.add_argument("--catalog-size", type=int, default=65536)
    verifier.add_argument("--num-envs", type=int, default=256, help="catalog entries read per reset")
    verifier.add_argument("--out", type=Path, required=True)
    verifier.set_defaults(handler=run_verify)

    cohorts = commands.add_parser("eval-cohorts", help="paired fixed-goal hidden and far-target evaluations")
    add_native(cohorts)
    cohorts.add_argument("--checkpoint", type=Path, action="append", required=True)
    cohorts.add_argument("--baseline-checkpoint", type=Path, action="append", default=[],
                         help="explicitly evaluate a v2/ABI5 visual policy under the new hold objective; "
                              "all encoder, observation and flight-control contracts must match")
    cohorts.add_argument("--eval-envs", type=int, default=256)
    cohorts.add_argument("--goal-refresh-steps", type=int, default=0,
                         help="0 measures deployable fixed goals; nonzero uses oracle simulator boxes")
    cohorts.add_argument("--out", type=Path, required=True)
    cohorts.set_defaults(handler=_run_cohorts)

    probe = commands.add_parser("probe", help="offline goal-localization probe on frozen encoder features")
    add_native(probe)
    add_control(probe)
    probe.add_argument("--encoders", type=lambda text: [item.strip() for item in text.split(",") if item.strip()],
                       default=DEFAULT_ENCODERS.split(","),
                       help="comma-separated visual arms (default: pretrained,baseline,mean)")
    probe.add_argument("--probe-envs", type=int, default=128)
    add_precision(probe)
    probe.add_argument("--train-frames", type=int, default=8192, help="protocol minimum 8192")
    probe.add_argument("--test-frames", type=int, default=4096, help="protocol minimum 4096")
    probe.add_argument("--epochs", type=int, default=20)
    probe.add_argument("--batch-size", type=int, default=128)
    probe.add_argument("--learning-rate", type=float, default=1e-3)
    probe.add_argument("--appearance", type=float, default=DEFAULTS.appearance,
                       help="appearance strength of catalog goal views and probe episodes (0 = plain render)")
    probe.add_argument("--out", type=Path, required=True, help="output directory for probe.json and probe.md")
    probe.set_defaults(handler=run_probe)

    benchmark = commands.add_parser("benchmark")
    add_native(benchmark)
    add_control(benchmark)
    add_learner(benchmark)
    benchmark.add_argument("--batch-sizes", type=lambda text: [int(item) for item in text.split(",")],
                           default=[64, 128])
    benchmark.add_argument("--iterations", type=int, default=20)
    benchmark.add_argument("--out", type=Path)
    benchmark.set_defaults(handler=run_benchmark)

    profile = commands.add_parser("profile")
    add_native(profile)
    add_control(profile)
    add_learner(profile)
    profile.add_argument("--iterations", type=int, default=1)
    profile.add_argument("--out", type=Path, required=True)
    profile.set_defaults(handler=run_profile)

    memory = commands.add_parser("memory-check")
    add_native(memory)
    add_control(memory)
    add_learner(memory)
    memory.add_argument("--repeats", type=int, default=3)
    memory.add_argument("--growth-tolerance-bytes", type=int, default=1 << 20)
    memory.add_argument("--out", type=Path)
    memory.set_defaults(handler=run_memory_check)

    verify = commands.add_parser("verify-trace")
    verify.add_argument("--trace", type=Path, required=True)
    verify.set_defaults(handler=run_verify_trace)


def build_parser():
    root = argparse.ArgumentParser(description=f"City drone visual-goal learner ({TASK}, ABI v{ABI_VERSION})")
    commands = root.add_subparsers(dest="command", required=True)
    _add_train_command(commands)
    _add_eval_and_mining_commands(commands)
    _add_diagnostic_commands(commands)
    return root


def main(process_started=None):
    started = time.monotonic() if process_started is None else process_started
    args = build_parser().parse_args()
    if getattr(args, "eval_envs", MIN_EPISODES) < MIN_EPISODES:
        raise SystemExit(f"--eval-envs must be at least {MIN_EPISODES} (one first episode per environment)")
    args.handler(args, started)
