from pathlib import Path

from dengine import run_simulation, SimulationArguments, VerbosityLevel
from dengine.config import ExperimentConfiguration

from src import (
    CustomCallback,
    CustomClient,
    CustomNet,
    CustomNetworking,
    CustomScenario,
    CustomTrainingEngine,
    custom_mnist_test,
    custom_mnist_train,
    custom_partitioning,
)


def main():
    """Run with: `python main.py`"""
    args = SimulationArguments(
        gpus=[0],
        dataset_directory=Path('datasets/'),
        dump_stdout=False,
        output_directory=Path('logs/'),
        resume_checkpoints=False,
        sanity_check=False,
        seed=123,
        torch_num_threads=1,
        verbosity=VerbosityLevel.info,
    )
    config = ExperimentConfiguration.model_validate({
        "name": "hello_world",
        "experiments_directory_root": str(args.output_directory),
        "seed": args.seed,
        "scenario": {
            "target": CustomScenario,
            "arguments": {"max_communication_rounds": 200, "common_init": True},
        },
        "graph": {"target": CustomNetworking},
        "dataset": {
            "train": {"target": custom_mnist_train},
            "test": {"target": custom_mnist_test},
        },
        "partitioning": {
            "target": custom_partitioning,
            "arguments": {"validation_percentage": 0.2},
        },
        "client": {
            "target": CustomClient,
            "arguments": {"use_weighted_avg": True},
            "local_model": {"target": CustomNet},
            "training_engine": {
                "target": CustomTrainingEngine,
                "arguments": {
                    "epochs": 5,
                    "lr": 0.001,
                    "optimizer": "SGD",
                    "patience": 100,
                    "training_batch_size": 128,
                    "validation_batch_size": 128,
                },
            },
        },
        "callbacks": [{"target": CustomCallback, "arguments": {"every_n_local_epochs": 5}}],
    })
    run_simulation(args, config)


if __name__ == "__main__":
    main()
