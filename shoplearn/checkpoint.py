"""Versioned JSON checkpoints, validated before use and replaced atomically."""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.training import GAMMA, Settings, TrainingState

VERSION = 1


class CheckpointError(ValueError):
    """A checkpoint cannot be read safely or does not match this program."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def save_checkpoint(path, state):
    """Write a complete sibling temporary file before replacing an existing checkpoint."""
    settings = asdict(state.settings)
    if math.isinf(settings["half_life"]):
        settings["half_life"] = "inf"
    mask = legal_mask(state.env.params)
    q = [[float(state.q[s, a]) if mask[s, a] else None
          for a in range(mask.shape[1])] for s in range(mask.shape[0])]
    payload = {
        "gamma": GAMMA, "settings": settings, "days_trained": state.days_trained,
        "q": q, "visits": state.visits.tolist(),
        "agent_rng": state.agent_rng.bit_generator.state, "env": state.env.get_state(),
    }
    envelope = {"format": "shoplearn", "version": VERSION,
                "payload": payload, "sha256": _digest(payload)}
    data = _canonical(envelope)
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".shoplearn-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _numeric_table(value, shape, name):
    if (not isinstance(value, list) or len(value) != shape[0]
            or any(not isinstance(row, list) or len(row) != shape[1] for row in value)):
        raise ValueError(f"{name} has the wrong shape")
    if any(type(item) not in (int, float) for row in value for item in row):
        raise ValueError(f"{name} must contain numbers")
    return np.asarray(value, dtype=float)


def _restore(payload):
    if not isinstance(payload, dict) or payload["gamma"] != GAMMA:
        raise ValueError("incompatible discount factor")
    settings_data = dict(payload["settings"])
    if settings_data.get("half_life") == "inf":
        settings_data["half_life"] = float("inf")
    settings = Settings(**settings_data)
    days = payload["days_trained"]
    if type(days) is not int or days < 1:
        raise ValueError("invalid total days")
    params = ShopParams(order_fixed_cost=settings.fee)
    mask = legal_mask(params)
    raw_q = payload["q"]
    # null is the portable JSON representation of an illegal Q entry (-infinity).
    if (not isinstance(raw_q, list) or len(raw_q) != mask.shape[0]
            or any(not isinstance(row, list) or len(row) != mask.shape[1] for row in raw_q)):
        raise ValueError("q has the wrong shape")
    q = np.full(mask.shape, -np.inf)
    for s, row in enumerate(raw_q):
        for a, value in enumerate(row):
            if mask[s, a]:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("q has an invalid legal entry")
                q[s, a] = value
            elif value is not None:
                raise ValueError("q has an invalid illegal entry")
    visits = _numeric_table(payload["visits"], mask.shape, "visits")
    if (not np.isfinite(visits).all() or (visits < 0).any()
            or (visits != np.floor(visits)).any() or visits[~mask].any()
            or visits.sum() != days):
        raise ValueError("visit counts do not match total days")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = payload["agent_rng"]
    env_data = payload["env"]
    if (type(env_data["stock"]) is not int or type(env_data["day"]) is not int
            or env_data["day"] != days % params.horizon or not isinstance(env_data["rng"], dict)):
        raise ValueError("environment does not match total days")
    env = InventoryEnv(params)
    env.set_state(env_data)
    return TrainingState(settings, q, visits, agent_rng, env, env_data["stock"], days)


def load_checkpoint(path):
    """Reject unreadable, corrupted, incompatible or internally invalid checkpoints."""
    try:
        envelope = json.loads(Path(path).read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if not isinstance(envelope, dict) or envelope.get("format") != "shoplearn":
            raise ValueError("unrecognized checkpoint format")
        if type(envelope.get("version")) is not int or envelope["version"] != VERSION:
            raise ValueError("unsupported checkpoint version")
        if envelope["sha256"] != _digest(envelope["payload"]):
            raise ValueError("checkpoint checksum mismatch")
        return _restore(envelope["payload"])
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint '{path}': {exc.strerror}") from None
    except (ValueError, TypeError, KeyError, OverflowError, IndexError, AttributeError,
            RecursionError) as exc:
        raise CheckpointError(f"invalid checkpoint '{path}': {exc}") from None
