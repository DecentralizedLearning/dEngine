# Label flip (data corruption)

This example studies how **corrupted training data** spreads through decentralized learning, and whether it matters *where* in the network the corruption sits.

Some MNIST images labeled `9` are swapped for images of a `4`, while the label stays `9`. Each corrupted sample is therefore a 4 that claims to be a 9 (a 4→9 label flip). We then measure how well the network still recognizes 4s and 9s on the clean test set.

![Per-class F1 and recall for digits 4 and 9, balanced vs unbalanced corruption](Plots.png)

## Setup

| | |
|---|---|
| Dataset | MNIST, 20% of each node's samples held out for validation. Test set is clean |
| Corruption | 95% of all training/validation `9`s replaced by unused `4` images (`alpha: 1.0`) |
| Topology | Barabási–Albert, 50 nodes, `m=1`, seeded with `--seed` |
| Aggregation | DecAvg, excluding the node's own model |
| Model | `CNNMnist` |
| Local training | SGD, 5 epochs, batch size 32, early stopping with patience 5 |
| Comm. rounds | 1000 |

The two experiments differ only in how the `9`s are distributed before corruption:

| Experiment | Partitioning | Where the corruption ends up |
|---|---|---|
| `Balanced Corruption,DecAvg,CNNMnist` | `random_iid_balanced`: every node gets the same share of each class | Spread across many nodes, starting from the best-connected ones |
| `Unbalanced Corruption,DecAvg,CNNMnist` | `random_iid_balanced_with_class_majority_hub`: the hub (highest-degree node) holds 95% of all `9`s | Almost entirely on the hub |

In both cases corruption is assigned by `global_corruption_with_centrality_priority`. It works out how many `9`s must be corrupted network-wide (`p` × all `9`s), then corrupts them node by node in decreasing order of degree until that number is reached.

In the plot, spreading the corruption out (**Balanced**) does far more damage to digit 4: recall stays around 50–65%, because many nodes learn that 4s are 9s. When the same corruption sits on the hub (**Unbalanced**), the rest of the network still recognizes 4s, with recall near 97%.

## How the corruption works

All the logic is in [`corruption.py`](corruption.py):

- **`CorruptedSupervisedDataset`** wraps a `SupervisedDataset`. `corrupt_in_place_by_index` blends each chosen sample with a random, never-before-used sample of `collateral_label`, in pixel space:
  `x' = (1 - alpha) * x + alpha * x_partner`.
  With `alpha = 1` the image is fully replaced, which makes this a label flip. Smaller values give a partial blend. The `is_corrupted` mask records which samples were changed.
- **`load_corrupted_mnist`** is a registered dataset that loads MNIST and wraps it in a `CorruptedSupervisedDataset`.
- **`global_corruption_with_centrality_priority`** is a registered partitioning step. It runs *after* the normal partitioning and corrupts samples in place. It then prints a per-node summary of class shares and corrupted counts.

## Parameters

These corruption and partitioning settings are fixed in `load_configurations()` in [`main.py`](main.py). They are not command-line overrides.

| Key | Default here | Meaning |
|---|---|---|
| `dataset.train.arguments.alpha` | `1.0` | Blend weight of the collateral image (1 = full replacement) |
| `dataset.train.arguments.collateral_label` | `4` | Class whose images are blended in |
| `partitioning[1].arguments.corruption_target` | `9` | Class whose samples get corrupted |
| `partitioning[1].arguments.p` | `0.95` | Fraction of all `corruption_target` samples to corrupt |
| `partitioning[0].arguments.hub_training_samples` | `0.95` | (Unbalanced only) Fraction of `9`s given to the hub |

## What's in this folder

| File | Content |
|------|---------|
| [`main.py`](main.py) | The two experiment configurations and the entry point. |
| [`corruption.py`](corruption.py) | Corrupted dataset, corrupting partitioning step, and summary printout. |
| [`Plots.png`](Plots.png) | Per-class F1 (top) and recall (bottom) for digits 4 and 9 over communication rounds. |

## Running

Run from this directory, since `main.py` imports `corruption` as a local module.

By default, `main.py` runs both 1000-round experiments sequentially, unbalanced first, with one parallel client. One configuration took about 10 hours on an RTX 2060 laptop GPU with `--num_parallel_clients 8`.

```bash
# Validate the configurations without training
python main.py --sanity_check

# Run both full 1000-round experiments (unbalanced first, then balanced)
python main.py --seed 123

# Train clients in parallel within each simulation (enables dataset caching)
python main.py --seed 123 --num_parallel_clients 25

# Run both experiments for two rounds with training
python main.py scenario.arguments.max_communication_rounds=2

# Quick smoke test with one round and no local training or client test calls
python main.py --debug
```

`--debug` runs one communication round without local training or client test inference and rejects conflicting round overrides. `ConfusionMatrixDumpOnAggregationEnd` still scores the clean test set after aggregation.

The positive numeric overrides are `scenario.arguments.max_communication_rounds`, `scenario.arguments.num_parallel_clients`, `graph.arguments.n`, `client.training_engine.arguments.lr`, and `client.training_engine.arguments.epochs`. The learning rate must be finite, the other values must be integers, and the graph must have at least 2 nodes. Unsupported keys and invalid values produce a nonzero command-line error before the engine loads. The example does not support `--config`.

Simulator options such as `--seed`, `--output_directory`, `--dataset_directory`, `--torch_num_threads`, `--dump_stdout`, and `--verbosity` also apply. Note that `VanillaDecentralizedSynch` selects CUDA automatically whenever `torch.cuda.is_available()`, so `--gpu -1` does not force CPU execution.
