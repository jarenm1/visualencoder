"""The ``train`` command: PPO with periodic validation and validation-based checkpoint selection,
then the held-out test of the best checkpoint and the run's JSON and markdown reports."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import torch

from .artifacts import emit, sha256
from .checkpoints import checkpoint, load_checkpoint, provenance, warm_start
from .envs import open_env
from .evaluation import evaluate_explore
from .features import FrozenFeatures
from .native import ABI_VERSION, TASK
from .perception import load_heads
from .policies import build_policy
from .ppo import BUCKET_WIDTH, LOSS_WIDTH, RESULT_WIDTH, ROLLOUT_WIDTH, LOSS_NAMES, Trainer
from .eval_runs import gps_modes
from .protocol import TEST_SEED, TEST_STYLE, TRAIN_STYLE, VALIDATION_SEED, VALIDATION_STYLE, seed_all, selection_success
from .run_config import commands_of, make_config, solvable_labels, training_settings

# Offsets into the finish_rollout result (ppo.RESULT_WIDTH): rollout statistics, loss terms, then
# per-bucket counters (BUCKET_COUNT entries for each of four metrics), then the weight-usage counters
# and the success EMA (three entries each).
BUCKET_COUNT = 3
WEIGHT_SLOTS = 3
LOSS_START = ROLLOUT_WIDTH
BUCKET_START = LOSS_START + LOSS_WIDTH
WEIGHTS_USED_START = BUCKET_START + BUCKET_WIDTH
WEIGHTS_NEXT_START = WEIGHTS_USED_START + WEIGHT_SLOTS
SUCCESS_EMA_START = WEIGHTS_NEXT_START + WEIGHT_SLOTS
# Wall budget kept back for the final validation, test and saves: a multiple of one validation's
# duration plus a fixed margin, and never below --final-reserve-seconds.
RESERVE_EVAL_MULTIPLIER = 3.8
RESERVE_MARGIN_SECONDS = 5


@dataclass
class _Selection:
    """Validation-based checkpoint selection: the best selection score so far, and how many
    validations have passed since it last improved."""
    best_success: float = -1.0
    stale: int = 0

    def observe(self, result):
        """Record one validation; True when it is the new best."""
        if result["selection_success"] > self.best_success:
            self.best_success = result["selection_success"]
            self.stale = 0
            return True
        self.stale += 1
        return False


def _bucket(values, metric):
    start = BUCKET_START + metric * BUCKET_COUNT
    return values[start:start + BUCKET_COUNT]


def training_record(steps, elapsed, values):
    """Decodes the fixed finish_rollout layout (see ppo.RESULT_WIDTH) into one learning-curve row."""
    (reward_mean, completed, success, collision, return_sum, explore_completed, explore_tiles_sum,
     claimed_in_view_steps, confused_steps) = values[:ROLLOUT_WIDTH]
    return {
        "steps": steps, "elapsed_seconds": elapsed,
        "reward_mean": reward_mean, "completed_episodes": completed,
        "success": success, "collision": collision,
        "episode_return": return_sum / completed if completed else None,
        "explore_completed": explore_completed,
        "explore_tiles_mean": explore_tiles_sum / explore_completed if explore_completed else None,
        "claimed_in_view_steps": claimed_in_view_steps, "confused_steps": confused_steps,
        "confusion_rate": confused_steps / claimed_in_view_steps if claimed_in_view_steps else None,
        **dict(zip(LOSS_NAMES, values[LOSS_START:BUCKET_START])),
        "bucket_completed": _bucket(values, 0),
        "bucket_success": _bucket(values, 1),
        "bucket_collision": _bucket(values, 2),
        "bucket_out_of_bounds": _bucket(values, 3),
        "weights_used": values[WEIGHTS_USED_START:WEIGHTS_NEXT_START],
        "weights_next": values[WEIGHTS_NEXT_START:SUCCESS_EMA_START],
        "success_ema": values[SUCCESS_EMA_START:],
    }


def _check_waypoint_args(args):
    if args.goal != "waypoint":
        return
    if args.memory_heads is None or not args.depth_view or args.encoder in ("hint", "state"):
        raise SystemExit("waypoint needs a visual encoder, --memory-heads and --depth-view")
    if (args.control != "velocity" or args.no_gps_fraction or args.coarse_hint_fraction
            or args.wrong_hint_fraction or args.goal_refresh_steps or args.explore_fraction
            or args.mask_confusion or args.category_goal_fraction or args.teacher_target or args.init_from):
        raise SystemExit("waypoint trains from scratch in velocity mode with a supplied precise hint and no image goal")


def _initial_policy(args, env, features):
    policy = build_policy(env, features, memory_heads=args.memory_heads, commands=commands_of(args),
                          depth_view=args.depth_view, teacher_target=args.teacher_target)
    if args.init_from is not None:
        warm_start(policy, load_checkpoint(args.init_from)["model"])
        if args.memory_heads is not None:
            # Perception heads belong to an encoder: a warm start from a policy on another
            # encoder must keep the heads trained for this one.
            policy.perception.load_state_dict(load_heads(args.memory_heads, features, env.device).state_dict())
    return policy


def _validate_policy(env, features, policy, config):
    """Validation split: both GPS modes, plus the explore command when the policy has one."""
    with env.execution():
        policy.eval()
        result = gps_modes(env, features, policy, VALIDATION_SEED, heuristics=False,
                           goal_refresh_steps=config.goal_refresh_steps)
        if policy.commands > 1:
            result["explore"] = evaluate_explore(env, features, policy, VALIDATION_SEED)
        policy.train()
    result["selection_success"] = selection_success(result, config)
    return result


def _rollout(trainer, env, config):
    """One PPO iteration (collect, update) and its finish_rollout statistics."""
    with env.execution():
        length = trainer.collect(config.rollout_steps)
        losses = trainer.update(length)
        values = trainer.finish_rollout(length, losses).cpu().tolist()
    if len(values) != RESULT_WIDTH:
        raise RuntimeError(f"finish_rollout returned {len(values)} values; expected {RESULT_WIDTH}")
    return values


def _test_best(args, features, config, best_path):
    """Held-out test of the best checkpoint: both GPS modes, plus the fixed-initial-goal variant
    when the goal refreshes."""
    saved = load_checkpoint(best_path)
    with open_env(args, args.eval_envs, TEST_SEED, TEST_STYLE) as test_env:
        with test_env.execution():
            policy = build_policy(test_env, features, saved)
            test = gps_modes(test_env, features, policy, TEST_SEED, goal_refresh_steps=config.goal_refresh_steps)
            fixed_goal_test = (gps_modes(test_env, features, policy, TEST_SEED, heuristics=False)
                               if config.goal_refresh_steps else None)
    return test, fixed_goal_test


def _run_summary(args, config, metadata, steps, best_success, test, fixed_goal_test, elapsed):
    return {
        "task": TASK, "abi_version": ABI_VERSION, "control_mode": metadata["control_mode"],
        "policy_mode": metadata["policy_mode"], "encoder": metadata["encoder"], "seed": args.seed,
        "width": metadata["width"], "height": metadata["height"], "control_hz": metadata["control_hz"],
        "cities": metadata["cities"],
        "steps": steps, "no_gps_fraction": args.no_gps_fraction, "aux_coefficient": args.aux_coefficient,
        "goal_refresh_steps": config.goal_refresh_steps,
        "goal_box_source": metadata["goal_box_source"],
        "waypoint": metadata.get("waypoint"),
        "fixed_goal_test_success": ({label: fixed_goal_test[label]["policy"]["success"]
                                     for label in ("gps", "no_gps")} if fixed_goal_test else None),
        "best_validation_selection_success": best_success,
        "test_success": {label: test[label]["policy"]["success"] for label in ("gps", "no_gps")},
        "test_success_wilson95": {label: test[label]["policy"]["success_wilson95"] for label in ("gps", "no_gps")},
        "elapsed_seconds_including_initialization_training_evaluation": elapsed,
        "wall_budget_seconds": args.wall_seconds or None,
        "within_wall_budget": elapsed <= args.wall_seconds if args.wall_seconds else None,
        "compile_excluded": True, "convergence_claim": False,
    }


def run_training(args, started):
    _check_waypoint_args(args)
    seed_all(args.seed)
    config = make_config(args)
    run = args.out
    run.mkdir(parents=True, exist_ok=True)
    features = FrozenFeatures(args.encoder, torch.device("cuda:0"), args.encoder_precision, args.goal)
    budget_end = started + args.wall_seconds if args.wall_seconds else float("inf")
    validations = []
    selection = _Selection()
    best_path, last_path = run / "best.pt", run / "last.pt"
    with (run / "learning-curves.jsonl").open("w") as curves, \
            open_env(args, args.num_envs, args.seed, TRAIN_STYLE) as env, \
            open_env(args, args.eval_envs, VALIDATION_SEED, VALIDATION_STYLE) as validation_env:
        with env.execution():
            policy = _initial_policy(args, env, features)
            trainer = Trainer(env, features, policy, config, solvable_labels(args, env))
            trainer.warmup(args.seed)
            metadata = provenance(env, features, training_settings(args))

        def validate():
            return _validate_policy(validation_env, features, policy, config)

        started_eval = time.monotonic()
        validate()  # Initial calibration: the evaluation duration sets the final reserve.
        eval_seconds = time.monotonic() - started_eval
        reserve = max(args.final_reserve_seconds, eval_seconds * RESERVE_EVAL_MULTIPLIER + RESERVE_MARGIN_SECONDS)
        next_validation = args.validation_every
        while trainer.steps < config.total_steps and time.monotonic() < budget_end - reserve:
            values = _rollout(trainer, env, config)
            curves.write(json.dumps(training_record(trainer.steps, time.monotonic() - started, values)) + "\n")
            curves.flush()
            if trainer.steps >= next_validation:
                next_validation += args.validation_every
                result = validate()
                validations.append({"steps": trainer.steps, "result": result})
                emit({"validations": validations}, run / "validation.json")
                print(json.dumps({"validation_steps": trainer.steps, "result": result}), flush=True)
                if selection.observe(result):
                    torch.save(checkpoint(policy, metadata, trainer.steps), best_path)
                torch.save(checkpoint(policy, metadata, trainer.steps), last_path)
                if args.patience and selection.stale >= args.patience:
                    print(json.dumps({"stopped": "validation stalled", "steps": trainer.steps,
                                      "validations_without_improvement": selection.stale}), flush=True)
                    break
        # Look-alike confusion steps per catalog entry (failure mining input).
        torch.save(trainer.confusion_by_catalog.cpu(), run / "confusion-by-catalog.pt")
        if trainer.levels is not None:
            torch.save(trainer.levels.state(), run / "hard-episodes.pt")
        final = validate()
        validations.append({"steps": trainer.steps, "result": final, "final": True})
        if selection.observe(final):
            torch.save(checkpoint(policy, metadata, trainer.steps), best_path)
        torch.save(checkpoint(policy, metadata, trainer.steps), last_path)
    emit({"validations": validations}, run / "validation.json")

    test, fixed_goal_test = _test_best(args, features, config, best_path)
    elapsed = time.monotonic() - started
    final_test = {"checkpoint": "best.pt", "checkpoint_sha256": sha256(best_path),
                  "control_mode": metadata["control_mode"], **test, "fixed_goal": fixed_goal_test}
    emit(final_test, run / "final-test.json")
    summary = _run_summary(args, config, metadata, trainer.steps, selection.best_success, test, fixed_goal_test,
                           elapsed)
    emit(summary, run / "summary.json")
    _write_report(run, summary, final_test)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _report_row(name, result):
    low, high = result["success_wilson95"] or (None, None)
    return (f"| {name} | {result['episodes']} | {result['success']:.3f} "
            f"[{low:.3f}, {high:.3f}] | {result['collision']:.3f} | "
            f"{result['out_of_bounds']:.3f} | {result['timeout']:.3f} |")


def _write_report(run, summary, test):
    lines = ["# City drone goal test", "", f"Task: `{summary['task']}`, ABI {summary['abi_version']}, "
             f"control `{summary['control_mode']}`, policy mode `{summary['policy_mode']}`, "
             f"steps {summary['steps']}, no-GPS fraction {summary['no_gps_fraction']}."]
    if summary["goal_refresh_steps"]:
        lines += ["", f"Goal refresh: every {summary['goal_refresh_steps']} steps, using simulator boxes. "
                  "This is oracle perception, not measured LLM grounding."]
    for label, title in (("gps", "GPS available"), ("no_gps", "GPS denied")):
        section = test[label]
        lines += ["", f"## {title}", "",
                  "| arm | episodes | success [Wilson 95%] | collision | out of bounds | timeout |",
                  "|---|---|---|---|---|---|", _report_row(summary["policy_mode"], section["policy"])]
        lines += [_report_row(name, result) for name, result in section["heuristics"].items()]
        if test.get("fixed_goal") is not None:
            lines.append(_report_row("policy, fixed initial goal", test["fixed_goal"][label]["policy"]))
        lines += ["", "Per visibility bucket (policy):", ""]
        lines += [f"- {name}: episodes {result['episodes']}, success {result.get('success')}"
                  for name, result in section["policy"]["buckets"].items()]
        lines += ["", "Per start (policy):", ""]
        lines += [f"- {name}: episodes {result['episodes']}, success {result.get('success')}"
                  for name, result in section["policy"]["start_landed"].items()]
    (run / "report.md").write_text("\n".join(lines) + "\n")
