from argparse import ArgumentParser
import math
from typing import Dict, Any, List, Tuple

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import ValidationError
from yaml import YAMLError

from dengine.bin.args_parser import cli_argument_parser
from dengine.config.builtins import BUILTINS
from dengine.config.utils import convert_to_nested_dict
from dengine import load_experiment_from_yamls
from dengine.bin.simulation import load_engine, run_simulation, SimulationArguments
from dengine.partitioning.iid import random_iid_balanced
from dengine.partitioning.noniid import random_iid_balanced_with_class_majority_hub
from dengine.models import CNNMnist

from corruption import load_corrupted_mnist, global_corruption_with_centrality_priority


def load_configurations(
    simulation_args: SimulationArguments,
    overrides: Dict[str, Any] = {}
):
    FILES = [
        BUILTINS.CORE.CORE,
        BUILTINS.CORE.DATASETS.MNIST,
        BUILTINS.CORE.SCENARIOS.DECENTRALIZED_HOMOGENOUS,
        BUILTINS.CORE.GRAPH.BA_MEDIUM,
        BUILTINS.CORE.CLIENT.CLIENT_DECAVG_SGD
    ]
    OVERRIDES = {
        # Full reproducibility (otherwise graph is not seeded)
        "graph.arguments.seed": simulation_args.seed,
        "scenario.arguments.max_communication_rounds": 1000,
        # Client
        "client.local_model.target": CNNMnist,
        "client.training_engine.arguments.patience": 5,
        "client.training_engine.arguments.epochs": 5,
        "client.arguments.include_myself": False,
        "client.training_engine.arguments.validation_batch_size": 512,
        "client.training_engine.arguments.training_batch_size": 32,
        # Dataset
        "dataset.train.target": load_corrupted_mnist,
        "dataset.train.arguments.collateral_label": 4,
        "dataset.train.arguments.alpha": 1.
    }
    OVERRIDES.update(overrides)

    balanced_corruption_config = load_experiment_from_yamls(
        files=FILES,
        overrides=convert_to_nested_dict({
            **OVERRIDES,
            "partitioning": [
                {"target": random_iid_balanced, "arguments": {
                    "validation_percentage": .2
                }},
                {"target": global_corruption_with_centrality_priority, "arguments": {
                    "p": .95,
                    "corruption_target": 9
                }}
            ],
        }),
        experiments_directory_root=str(simulation_args.output_directory.absolute()),
        seed=simulation_args.seed,
    )
    balanced_corruption_config.name = (
        "Balanced Corruption,DecAvg,"
        f"{balanced_corruption_config.client.local_model.target}"
    )

    unbalanced_corruption_config = load_experiment_from_yamls(
        files=FILES,
        overrides=convert_to_nested_dict({
            **OVERRIDES,
            "partitioning": [
                {"target": random_iid_balanced_with_class_majority_hub, "arguments": {
                    "validation_percentage": .2,
                    "hub_training_samples": .95,
                    "classes": [9],
                }},
                {"target": global_corruption_with_centrality_priority, "arguments": {
                    "p": .95,
                    "corruption_target": 9
                }}
            ],
        }),
        experiments_directory_root=str(simulation_args.output_directory.absolute()),
        seed=simulation_args.seed,
    )
    unbalanced_corruption_config.name = (
        "Unbalanced Corruption,DecAvg,"
        f"{unbalanced_corruption_config.client.local_model.target}"
    )

    return [
        unbalanced_corruption_config,
        balanced_corruption_config,
    ]


ALLOWED_OVERRIDES: Dict[str, Tuple[type, int | float]] = {
    "scenario.arguments.max_communication_rounds": (int, 1),
    "scenario.arguments.num_parallel_clients": (int, 1),
    # BA_MEDIUM uses m=1 (requiring n > m) and hub partitioning splits across n - 1 non-hub nodes
    "graph.arguments.n": (int, 2),
    "client.training_engine.arguments.lr": (float, 0.0),
    "client.training_engine.arguments.epochs": (int, 1),
}


def _parse_override(arg: str) -> Tuple[str, Any]:
    if arg.startswith("-") or "=" not in arg:
        raise ValueError(f"unrecognized arguments: {arg}")
    key, raw_value = arg.split("=", 1)
    if key not in ALLOWED_OVERRIDES:
        allowed = ", ".join(ALLOWED_OVERRIDES)
        raise ValueError(f"unsupported override {key!r} (supported: {allowed})")
    raw_text = raw_value.strip()
    if not raw_text:
        raise ValueError(f"invalid override {arg!r}: missing value")
    try:
        parsed = OmegaConf.from_dotlist([arg])
        value = OmegaConf.select(parsed, key)
    except (
        OmegaConfBaseException,
        YAMLError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AssertionError,
    ) as exc:
        raise ValueError(f"invalid override {arg!r}: {exc}") from exc
    if OmegaConf.is_config(value) or isinstance(value, bool):
        raise ValueError(f"invalid override {arg!r}: expected a numeric value")

    expected_type, minimum = ALLOWED_OVERRIDES[key]
    if expected_type is int:
        try:
            exact_int = int(raw_text)
        except ValueError as exc:
            raise ValueError(
                f"invalid override {arg!r}: expected an integer >= {minimum}"
            ) from exc
        if not isinstance(value, int) or value != exact_int or value < minimum:
            raise ValueError(
                f"invalid override {arg!r}: expected an integer >= {minimum}"
            )
        return key, value

    if not isinstance(value, (int, float)):
        raise ValueError(f"invalid override {arg!r}: expected a finite number > 0")
    try:
        exact_float = float(raw_text)
        numeric_value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"invalid override {arg!r}: expected a finite number > 0"
        ) from exc
    if (
        not (
            math.isfinite(exact_float)
            and math.isfinite(numeric_value)
            and math.isclose(numeric_value, exact_float, rel_tol=1e-12, abs_tol=0.0)
        )
        or numeric_value <= minimum
    ):
        raise ValueError(f"invalid override {arg!r}: expected a finite number > 0")
    return key, numeric_value


def dotlist_to_overrides(dotlist: List[str]) -> Dict[str, Any]:
    """Parse and validate supported numeric key=value overrides."""
    return dict(_parse_override(arg) for arg in dotlist)


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--num_parallel_clients",
        type=int,
        default=1,
        help="Number of clients to run in parallel in each simulation (default: 1)."
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Quick smoke test: skips local training and testing and runs a single communication round"
    )
    try:
        simulation_args, _ = cli_argument_parser(parser)
    except (
        OmegaConfBaseException,
        YAMLError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AssertionError,
    ) as exc:
        parser.error(str(exc))
    # Unknown arguments must be supported numeric dotlist overrides
    extra_arguments, dotlist = parser.parse_known_args()
    if not_dotlist := [arg for arg in dotlist if arg.startswith("-") or "=" not in arg]:
        parser.error(f"unrecognized arguments: {' '.join(not_dotlist)}")
    if extra_arguments.num_parallel_clients < 1:
        parser.error("--num_parallel_clients must be >= 1")
    if simulation_args.torch_num_threads < 1:
        parser.error("--torch_num_threads must be >= 1")
    try:
        cli_overrides = dotlist_to_overrides(dotlist)
    except ValueError as exc:
        parser.error(str(exc))

    # ┌──────────────────────────────────┐
    # │  Configuration                   │
    # └──────────────────────────────────┘
    num_parallel_clients = cli_overrides.get(
        "scenario.arguments.num_parallel_clients",
        extra_arguments.num_parallel_clients,
    )
    client_parallelism_overrides = {}
    if num_parallel_clients > 1:
        client_parallelism_overrides = {
            "scenario.arguments.num_parallel_clients": num_parallel_clients,
            "dataset.train.arguments.use_cache": True,
            "dataset.test.arguments.use_cache": True,
        }
    debug_argument = {}
    if extra_arguments.debug:
        if cli_overrides.get("scenario.arguments.max_communication_rounds", 1) != 1:
            parser.error(
                "--debug runs a single communication round and cannot be combined with "
                "scenario.arguments.max_communication_rounds != 1"
            )
        debug_argument = {
            "client.arguments.debug_skip_training": True,
            "client.arguments.debug_skip_test": True,
            # ConfusionMatrixDumpOnAggregationEnd still scores the test set after every
            # aggregation, so 1000 rounds would take hours even without training
            "scenario.arguments.max_communication_rounds": 1,
        }

    try:
        configurations = load_configurations(
            simulation_args,
            {**client_parallelism_overrides, **cli_overrides, **debug_argument},
        )
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        )
        parser.error(f"invalid configuration: {details}")

    # ┌──────────────────────────────────┐
    # │  Simulation                      │
    # └──────────────────────────────────┘
    for cfg in configurations:
        try:
            if simulation_args.sanity_check:
                run_simulation(simulation_args, cfg, verbose=False)
                continue
            loaded_engine = load_engine(simulation_args, cfg, verbose=False)
            loaded_engine.run()
        except KeyboardInterrupt:
            return
        except Exception as e:
            raise RuntimeError(f"Config {cfg.name} failed: {e}") from e


if __name__ == "__main__":
    main()
