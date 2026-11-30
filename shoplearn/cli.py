"""Command-line contract for training, evaluation and route comparison."""

import argparse
import hashlib
import json
import sys

import numpy as np

from lab08_core import compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, TrainingState


class CommandError(ValueError):
    """An actionable user error, printed once without a traceback."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CommandError(message)


def _integer_at_least(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("must be an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}")
        return value
    return parse


def build_parser():
    parser = Parser(prog="python -m shoplearn", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    train = commands.add_parser("train", help="learn for new days, optionally resuming", allow_abbrev=False)
    train.add_argument("--fee", type=_integer_at_least(0), required=True)
    train.add_argument("--days", type=_integer_at_least(1), required=True)
    train.add_argument("--seed", type=_integer_at_least(0), required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=float)
    train.add_argument("--half-life", type=float)
    train.add_argument("--epsilon", type=float)
    evaluate = commands.add_parser("evaluate", help="score a checkpoint", allow_abbrev=False)
    evaluate.add_argument("file")
    compare = commands.add_parser("compare", help="compare all three routes", allow_abbrev=False)
    compare.add_argument("--fee", type=_integer_at_least(0), required=True)
    compare.add_argument("--days", type=_integer_at_least(1), required=True)
    compare.add_argument("--n-seeds", type=_integer_at_least(2), required=True)
    return parser


def _train(args):
    requested = Settings(args.fee, args.seed,
                         0.5 if args.alpha is None else args.alpha,
                         50.0 if args.half_life is None else args.half_life,
                         0.2 if args.epsilon is None else args.epsilon)
    if args.resume is None:
        state = TrainingState.start(requested)
    else:
        state = load_checkpoint(args.resume)
        for name in ("fee", "seed", "alpha", "half_life", "epsilon"):
            if getattr(args, name) is not None and getattr(requested, name) != getattr(state.settings, name):
                raise CommandError(f"{name.replace('_', '-')} does not match checkpoint")
    state.advance(args.days)
    save_checkpoint(args.out, state)
    return {"checkpoint": args.out, "days_trained": state.days_trained,
            "fee": state.settings.fee, "seed": state.settings.seed}


def _evaluate(path):
    state = load_checkpoint(path)
    params = state.env.params
    policy = greedy_policy(state.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": state.days_trained, "fee": state.settings.fee,
        "seed": state.settings.seed, "score": score, "optimum": optimum,
        "regret": optimum - score, "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(np.ascontiguousarray(state.q, dtype="<f8").tobytes()).hexdigest(),
    }


def _compare(args):
    from lab08_core import ShopParams

    comparison = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update,
        q_steps=args.days, seeds=tuple(range(args.n_seeds)),
    )
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": comparison.optimum, "routes": comparison.rows()}


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
        if args.command == "train":
            result = _train(args)
        elif args.command == "evaluate":
            result = _evaluate(args.file)
        else:
            result = _compare(args)
        print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        message = str(exc).replace("\n", " ")
        print(f"error: {message}", file=sys.stderr)
        return 2
