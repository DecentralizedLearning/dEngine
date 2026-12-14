# dEngine 🍋 — A Decentralized Learning Framework
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DecentralizedLearning/dEngine/blob/main/examples/MNIST/dEngine-MNIST.ipynb)

**dEngine** is a Python simulation framework for research on **decentralized, federated, and gossip-style machine learning**. It lets you define a population of clients, a communication topology, a data partitioning strategy, and a training/aggregation scenario in a single YAML file, then run the whole simulation on one machine (CPU or GPU) with PyTorch.

It's built for researchers who want to iterate quickly on collaborative-learning algorithms (federated averaging, decentralized gossip averaging, and beyond) without re-implementing the simulation plumbing (network graphs, dataset partitioning, checkpointing, metrics) for every project.

## Why dEngine?

- **Config-driven experiments.** Every experiment — graph topology, dataset, partitioning, client behavior, aggregation rule — is declared in YAML and validated with [Pydantic](https://docs.pydantic.dev/) via [OmegaConf](https://omegaconf.readthedocs.io/). Swap a topology or a training strategy by pointing to a different config, no code changes required.
- **Pluggable scenarios.** Ships with reference implementations of **centralized**, **federated (FedAvg)**, **decentralized gossip averaging**, etc., plus an event-driven scenario API (`SyncEngine`, `Depends`, custom `Event`s) for building your own.
- **Realistic communication graphs.** Static and dynamic topologies out of the box (Erdős–Rényi, Barabási–Albert, complete graph, star, or your own via [NetworkX](https://networkx.org/)), including support for time-varying contact graphs.
- **Flexible data partitioning.** Built-in IID and non-IID partitioning strategies (including hub/non-hub variants) for splitting a dataset across clients.
- **Batteries included.** Reference datasets (MNIST, EMNIST, CIFAR-10/100) and models (MLP, small CNNs, ResNet), plus callbacks for checkpointing, logging, and metrics/analysis utilities (confusion matrices, partitioning plots, experiment reports).
- **Composable via `BUILTINS`.** Mix and match built-in configs (`dengine.BUILTINS.CORE...`) with your own custom config files and CLI overrides.

## Installation

dEngine requires **Python ≥ 3.13**.

```bash
pip install git+https://github.com/DecentralizedLearning/dEngine.git
```

This installs the `dengine` package along with its dependencies (PyTorch, torchvision, NetworkX, OmegaConf, Pydantic, scikit-learn, pandas, matplotlib, and others — see `pyproject.toml`).

## Quick start
dEngine can be used at three levels of complexity:
* **Configuration files** (easiest): compose built-in or custom YAML configs, no code required.
* **Custom inheritance** (intermediate): subclass clients, scenarios, or strategies; requires some knowledge of dEngine's internals.
* **Event engines** (advanced): build fully custom scenarios on top of the event-driven API.

The fastest way to get started is to combine the built-in configuration files. Pick one entry from each group below (callbacks can be combined), then build and run the engine:
```python
from pathlib import Path

from dengine import (
    load_experiment_from_yamls_deep_merge,
    load_engine,
    SimulationArguments,
    VerbosityLevel,
    BUILTINS
)

simulation_args = SimulationArguments(
    gpus=[0],
    torch_num_threads=1,
    verbosity=VerbosityLevel.silent,
    seed=123,
    resume_checkpoints=False,
    sanity_check=False,
    dump_stdout=False,
    dataset_directory=Path("./datasets"),
    output_directory=Path("./logs")
)

configurations = load_experiment_from_yamls_deep_merge(
    files=[
        # Choose one (or more for callbacks) among each group.
        #
        # ╔══════════════════╗
        # ║ Scenario         ║
        # ╚══════════════════╝
        BUILTINS.V1.SCENARIOS.DECENTRALIZED_HOMOGENOUS,
        # BUILTINS.V1.SCENARIOS.DECENTRALIZED_HETEROGENEOUS,
        # BUILTINS.V1.SCENARIOS.FEDERATED_HOMOGENOUS,
        # BUILTINS.V1.SCENARIOS.FEDERATED_HETEROGENEOUS,
        # BUILTINS.V1.SCENARIOS.CENTRALIZED,

        # ╔══════════════════╗
        # ║ Graph (Topology) ║
        # ╚══════════════════╝
        BUILTINS.V1.GRAPH.BA_N50_M1,              # Barabási–Albert, m=1, 50 nodes
        # BUILTINS.V1.GRAPH.BA_N10_M1,            # Barabási–Albert, m=1, 10 nodes
        # BUILTINS.V1.GRAPH.ER_N50_P07,           # Erdős–Rényi, p=0.7, 50 nodes
        # BUILTINS.V1.GRAPH.ER_N10_P07,           # Erdős–Rényi, p=0.7, 10 nodes
        # BUILTINS.V1.GRAPH.STAR_N50,             # Star graph: one center node connected to 50 nodes
        # BUILTINS.V1.GRAPH.STAR_N10,             # Star graph: one center node connected to 10 nodes
        # BUILTINS.V1.GRAPH.COMPLETE_N50,         # Use this for Federated (convention: topology is ignored)
        # BUILTINS.V1.GRAPH.CENTRALIZED_GRAPH,    # Use this for Centralized Scenario

        # ╔══════════════════╗
        # ║ Client           ║
        # ╚══════════════════╝
        BUILTINS.V1.CLIENT.CLIENT_DECAVG_ADAM,
        # BUILTINS.V1.CLIENT.CLIENT_DECAVG_SELF_ADAM,
        # BUILTINS.V1.CLIENT.CLIENT_DECAVG_SELF_WEIGHTED_ADAM,
        # BUILTINS.V1.CLIENT.CLIENT_FEDERATED_ADAM,    # Use this for Federated Scenario
        # BUILTINS.V1.CLIENT.CLIENT_CENTRALIZED_ADAM,  # Use this for Centralized Scenario

        # ╔══════════════════╗
        # ║ Dataset          ║
        # ╚══════════════════╝
        # BUILTINS.V1.DATASETS.CIFAR100,  # WideResNetClassifier (depth=28, widen_factor=10, dropout=0.3)
        # BUILTINS.V1.DATASETS.CIFAR10,   # WideResNetClassifier (depth=10, widen_factor=5, dropout=0.3)
        BUILTINS.V1.DATASETS.MNIST,       # CNNMnist (conv=[10, 20], kernel=5, fc=[320, 50], dropout=0.5)

        # ╔══════════════════╗
        # ║ Partitioning     ║
        # ╚══════════════════╝
        BUILTINS.V1.PARTITIONING.IID,             # IID over all classes
        # BUILTINS.V1.PARTITIONING.IID_BALANCED,  # IID truncated so each class has an equal number of samples
        # BUILTINS.V1.PARTITIONING.ZIPF_16,       # Zipf (alpha=1.6)

        # ╔══════════════════╗
        # ║ Callbacks        ║
        # ╚══════════════════╝
        # BUILTINS.V1.CALLBACKS.MODEL_DUMP_ON_LOCAL_TRAIN_END_CALLBACK,
        BUILTINS.V1.CALLBACKS.LOSS_DUMP_CALLBACK,
        # BUILTINS.V1.CALLBACKS.CONFUSION_MATRIX_DUMP_ON_COMM_ROUND_END_CALLBACK,
        # BUILTINS.V1.CALLBACKS.CONFUSION_MATRIX_DUMP_ON_AGGREGATION_END,
        # BUILTINS.V1.CALLBACKS.CONFUSION_MATRIX_DUMP_ON_TEST_INFERENCE_END,
        # BUILTINS.V1.CALLBACKS.MODEL_DUMP_ON_EPOCH_END_CALLBACK,             # Use this for Centralized Scenario
        # BUILTINS.V1.CALLBACKS.CONFUSION_MATRIX_DUMP_ON_EPOCH_END_CALLBACK,  # Use this for Centralized Scenario
    ],
    experiments_directory_root=str(simulation_args.output_directory.absolute()),
    seed=simulation_args.seed,
)
engine = load_engine(simulation_args, configurations, verbose=False)
engine.run()
```

Results (losses, checkpoints, confusion matrices, depending on the selected callbacks) are written to `output_directory`.

dEngine also installs a command-line entry point:

```bash
dengine-simulate --config <your_config.yml> --gpu 0 --output_directory logs/
```

Run `dengine-simulate --help` (or `python main.py --help` from an example) to see all CLI options, including `--sanity_check` to validate a config without running it, `--seed`, `--dataset_directory`, and `--resume_checkpoints`.

### Where to go next

The [`examples/`](./examples) directory contains runnable projects. A suggested learning path:

1. **Overriding configs and running experiments in parallel** → [`examples/MNIST`](./examples/MNIST). Start here once your first built-in experiment runs.
2. **Custom inheritance** → [`examples/HelloWorld`](./examples/HelloWorld). Shows how to customize clients and scenarios.
3. **Event engines** → [`examples/events`](./examples/events/). Standard scenarios such as `VanillaDecentralizedSequential` or `VanillaFederatedScenario` implement `run` as a simple loop over communication rounds; event engines instead process a stream of events, which allows much more flexible (e.g. asynchronous or distributed) simulations.

All examples:

- [`examples/MNIST`](./examples/MNIST): minimal example of decentralized training on MNIST.
- [`examples/HelloWorld`](./examples/HelloWorld): implements a complex use case involving advanced customization.
- [`examples/Scaffold`](./examples/Scaffold): the SCAFFOLD federated optimization algorithm.
- [`examples/GAN`](./examples/GAN): decentralized training of a generative model.
- [`examples/events`](./examples/events/): advanced events API and distributed runtime
- [`examples/LLMs`](./examples/LLMs): decentralized training of large language models (requires a GPU with at least 80 GB of memory, e.g. an A100 80GB).

## Project structure

```
dEngine/
├── dengine/                  # The core library
│   ├── bin/                  # Simulation entry point & CLI argument parsing
│   ├── config/                # Experiment config loading, schemas, and BUILTINS
│   ├── graph/                 # Network topology abstractions (static & dynamic)
│   ├── dataset/                # Built-in datasets (MNIST, EMNIST, CIFAR-10/100)
│   ├── partitioning/           # IID / non-IID data partitioning strategies
│   ├── models/                 # Reference model architectures
│   ├── scenarios/               # Centralized, federated, decentralized & event-driven engines
│   ├── training_strategies/     # Local update strategies
│   ├── callbacks/                # Checkpointing, logging, and hooks
│   ├── analysis/                  # Post-hoc metrics, plots, and experiment reports
│   └── interfaces.py              # Core protocols/interfaces used across the framework
├── configs/                   # Built-in YAML configs (graphs, datasets, partitioning, scenarios)
├── examples/                   # Runnable example projects
├── tests/                       # Test suite
└── bin/                          # Auxiliary scripts (dataset normalization, schedule generation, etc.)
```

## Built-in configs

dEngine ships with ready-to-use configs under [`configs/core`](./configs/core), addressable through `dengine.BUILTINS`:

| Category | Options |
|---|---|
| **Graph** | Barabási–Albert (small/medium), Erdős–Rényi (small/medium), complete graph, star, centralized |
| **Dataset** | MNIST (full/reduced), CIFAR-10 (standard/fast), CIFAR-100 |
| **Partitioning** | IID, non-IID, IID balanced excluding hub, IID/non-IID hub mix |
| **Scenario** | Centralized, Federated, Decentralized (homogeneous), Decentralized (heterogeneous) |

## Related projects

- [`dengine-uciml`](https://github.com/DecentralizedLearning/dengine-uciml): extends dEngine with support for the UCI Machine Learning Repository datasets.
- [`dengine-timm`](https://github.com/DecentralizedLearning/dengine-timm): extends dEngine with support for [timm](https://huggingface.co/timm) (PyTorch Image Models) architectures.
- [`dengine-vit-pytorch`](https://github.com/DecentralizedLearning/dengine-vit-pytorch): extends dEngine with support for the Vision Transformer models from [vit-pytorch](https://github.com/lucidrains/vit-pytorch).
- [`notebooks`](https://github.com/DecentralizedLearning/notebooks): notebooks for visualizing and analyzing dEngine experiment results.

## License

dEngine is released under the [MIT License](./LICENSE).

## Citing
As of today you can either cite one of these two papers:
* Sabella, Samuele, et al. "[Operating Regimes of Decentralized Learning Under Mobility and Bandwidth Constraints.](https://arxiv.org/abs/2606.28342)" arXiv preprint arXiv:2606.28342 (2026).
* Sabella, Samuele, et al. "[The Built-In Robustness of Decentralized Federated Averaging to Bad Data.](https://arxiv.org/pdf/2502.18097?)" 2025 International Joint Conference on Neural Networks (IJCNN). IEEE, 2025.

> **Note**:
> Full source code will be released soon as we finalize upcoming extensions

## Pull Request & Commit Guidelines
* **Linear History is mandatory**. Rebase!
* **One commit per file:** Keep commits atomic by limiting each commit to a single modified file.
* **Write clear commit titles:** Commit titles are important for tracking changes and generating release notes. Use a descriptive, imperative summary.

## AI-Assisted Contributions
Time is sacred and human learning/understanding is the final goal.

Given that nowadays LLMs have lowered the requirements of writing software, a few guidelines are needed to steer the project correctly. Specifically, while writing thousands of lines has become extremely cheap, reviewing them is extremely costly. Due to a lack of time/energy, I feel the need to filter contributions before starting a code review. Contributions should come from people who have real interest in the project.

Throughout these few lines, I will refer to **"blind contributions"** as PRs for the sake of contributing, which lack an underlying motivation or interest in the project.

* Blind contributions are not welcome.
* Low-hanging fruits, issues which are marked as entry level, are there to let newcomers understand the project and learn better how to interact with or extend the codebase.
* Before contributing to the project, ask yourself:
  - Do I have or am I building sufficient background to understand and appreciate this work?
  - Do I like working in decentralized learning?
  - Have I used, or do I plan to use, the repository for my own work?

  If the answers to these questions are positive, then please contact me personally via email (samuele.sabella@iit.cnr.it). The project is still basically a solo-developer project and sharing the experience in the field is extremely valuable.
* In case you do not agree with the policy, you are free to fork this repo and manage it as you like since it is distributed with an MIT license.
