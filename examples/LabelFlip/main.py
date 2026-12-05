from typing import Dict, Any, List
from argparse import ArgumentParser

from omegaconf import OmegaConf
from pydantic import ValidationError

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


def dotlist_to_overrides(dotlist: List[str]) -> Dict[str, Any]:
    """["a.b=2"] -> {"a.b": 2}, with values parsed as dengine-simulate parses them."""
    parsed = OmegaConf.from_dotlist(dotlist)
    overrides = {}
    for arg in dotlist:
        key = arg.split("=", 1)[0]
        value = OmegaConf.select(parsed, key)
        overrides[key] = OmegaConf.to_container(value) if OmegaConf.is_config(value) else value
    return overrides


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
    simulation_args, _ = cli_argument_parser(parser)
    # Unknown arguments must be dotlist overrides, e.g. scenario.arguments.max_communication_rounds=2
    extra_arguments, dotlist = parser.parse_known_args()
    if not_dotlist := [arg for arg in dotlist if arg.startswith("-") or "=" not in arg]:
        parser.error(f"unrecognized arguments: {' '.join(not_dotlist)}")
    cli_overrides = dotlist_to_overrides(dotlist)

    # ┌──────────────────────────────────┐
    # │  Configuration                   │
    # └──────────────────────────────────┘
    client_parallelism_overrides = {}
    if extra_arguments.num_parallel_clients > 1:
        client_parallelism_overrides = {
            "scenario.arguments.num_parallel_clients": extra_arguments.num_parallel_clients,
            "dataset.train.arguments.use_cache": True,
            "dataset.test.arguments.use_cache": True,
        }
    debug_argument = {}
    if extra_arguments.debug:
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
            {**debug_argument, **client_parallelism_overrides, **cli_overrides}
        )
    except ValidationError as e:
        print("\n❌ Failed to parse the configuration due to the following validation errors: ")
        for err in e.errors():
            loc = ".".join(str(part) for part in err['loc'])
            print(f" - {loc}: {err['msg']} (type: {err.get('type', 'unknown')})")
        return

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
            raise RuntimeError(f"Config {configurations} failed: {e}") from e


if __name__ == "__main__":
    main()
