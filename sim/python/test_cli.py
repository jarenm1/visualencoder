"""Command-line dispatch: the subcommand table and the evaluation-episode floor."""
import argparse
import sys
import unittest
from pathlib import Path
from unittest import mock

from sim_rl import cli
from sim_rl.protocol import MIN_EPISODES

SUBCOMMANDS = {"train", "eval", "eval-hard", "mine", "post-train", "refine", "confusion-probe", "perception",
               "count-eval", "verify", "eval-cohorts", "probe", "benchmark", "profile", "memory-check",
               "verify-trace"}


class BuildParserTest(unittest.TestCase):
    def test_exposes_every_subcommand(self):
        subparsers = next(action for action in cli.build_parser()._actions
                          if isinstance(action, argparse._SubParsersAction))
        self.assertEqual(set(subparsers.choices), SUBCOMMANDS)


class MainTest(unittest.TestCase):
    def test_rejects_too_few_eval_episodes_before_any_handler_runs(self):
        argv = ["sim", "eval", "--checkpoint", "c.pt", "--eval-envs", str(MIN_EPISODES - 1)]
        with mock.patch.object(cli, "run_eval") as handler, mock.patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(SystemExit, f"--eval-envs must be at least {MIN_EPISODES}"):
                cli.main()
        handler.assert_not_called()

    def test_dispatches_the_subcommand_with_its_arguments_and_start_time(self):
        argv = ["sim", "eval", "--checkpoint", "c.pt", "--eval-envs", str(MIN_EPISODES)]
        with mock.patch.object(cli, "run_eval") as handler, mock.patch.object(sys, "argv", argv):
            cli.main(process_started=12.5)
        handler.assert_called_once()
        args, started = handler.call_args.args
        self.assertEqual((args.checkpoint, args.eval_envs, started), (Path("c.pt"), MIN_EPISODES, 12.5))


if __name__ == "__main__":
    unittest.main()
