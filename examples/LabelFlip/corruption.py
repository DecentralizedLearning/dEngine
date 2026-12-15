from typing import Dict, Any, List

import torch
from torch import Tensor

from dengine.graph import Graph
from dengine.partitioning import TYPE_DATASET_PARTITIONING
from dengine.dataset import SupervisedDataset
from dengine.partitioning import register_partitioning

from dengine.dataset.decorators import register_dataset
from dengine.dataset.mnist import load_mnist


class CorruptedSupervisedDataset(SupervisedDataset):
    def __init__(self, *args, alpha: float, collateral_label: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.collateral_label = collateral_label
        self.is_corrupted = torch.zeros(len(self.targets), dtype=torch.bool)
        # Tracks collateral samples already used as partners, so that each one is
        # drawn at most once across all calls to corrupt_in_place_by_index
        self.is_used_partner = torch.zeros(len(self.targets), dtype=torch.bool)
        self.alpha = alpha

    @classmethod
    def from_dataset(cls, dataset: SupervisedDataset, alpha: float, collateral_label: int):
        return cls(
            data=dataset.data,
            targets=dataset.targets,
            use_cache=dataset._use_cache,
            root=dataset.root,
            transform=dataset.transform,
            target_transform=dataset.target_transform,
            alpha=alpha,
            collateral_label=collateral_label
        )

    def corrupt_in_place_by_index(self, indices: List[int]):
        if len(indices) == 0:
            return
        idx = torch.as_tensor(indices, dtype=torch.long)

        # For each corrupted sample, pick a random partner from the collateral label,
        # sampling without replacement (a partner can never be selected twice)
        available = (self.targets == self.collateral_label) & ~self.is_used_partner
        pool = available.nonzero(as_tuple=True)[0]
        if len(idx) > len(pool):
            raise ValueError(
                f"Not enough unused samples of collateral label {self.collateral_label}: "
                f"requested {len(idx)}, available {len(pool)}"
            )
        partners = pool[torch.randperm(len(pool))[:len(idx)]]
        self.is_used_partner[partners] = True

        # Pixel-space interpolation: x' = (1 - alpha) * x + alpha * x_partner
        x = self.data[idx].float()
        x_partner = self.data[partners].float()
        mixed = (1 - self.alpha) * x + self.alpha * x_partner
        self.data[idx] = mixed.round().clamp(0, 255).to(self.data.dtype)
        self.is_corrupted[idx] = True
        # The cache is rebuilt only when self.data is a new object, which an in-place write is not
        self._cache = None


@register_dataset()
def load_corrupted_mnist(
    alpha: float,
    collateral_label: int,
    *args, **kwargs
) -> CorruptedSupervisedDataset:
    return CorruptedSupervisedDataset.from_dataset(
        load_mnist(*args, **kwargs), alpha, collateral_label
    )


def corruptible_indices(node_partition) -> Tensor:
    return torch.cat([torch.as_tensor(node_partition[s], dtype=torch.long) for s in ["train", "validation"]])


def subsample_class_indices(dataset: SupervisedDataset, subset: Tensor, target, p: float) -> List[int]:
    (rel_indices,) = torch.where(dataset.targets[subset] == target)
    num_to_sample = round(len(rel_indices) * p)
    perm = torch.randperm(len(rel_indices))[:num_to_sample]
    abs_indices = subset[rel_indices[perm]]
    return abs_indices.tolist()


def compute_corruption_distribution(
    graph_nodes,
    dataset: SupervisedDataset,
    partitions: TYPE_DATASET_PARTITIONING,
    corruption_target,
    global_corruption_percentage: float
) -> Dict[Any, float]:
    corruption_distribution = {}

    # Count samples for each class
    class_counts_by_nodeid = {}
    for nodeid in graph_nodes:
        Y = dataset.targets[corruptible_indices(partitions[nodeid])]
        class_counts_by_nodeid[nodeid] = len(Y[Y == corruption_target])

    # Compute the percentage given the total class cardinality available
    class_samples_global_count = sum(class_counts_by_nodeid.values())
    total_corrupted_samples = int(class_samples_global_count * global_corruption_percentage)

    # Compute for each node the percentage of samples it must corrupt
    current_corupted_samples = 0
    for nodeid in graph_nodes:
        if class_counts_by_nodeid[nodeid] == 0:
            continue
        required_node_corrupted_samples = max(total_corrupted_samples - current_corupted_samples, 0)
        if required_node_corrupted_samples == 0:
            return corruption_distribution
        actual_node_corrupted_samples = min(required_node_corrupted_samples, class_counts_by_nodeid[nodeid])
        current_corupted_samples += actual_node_corrupted_samples
        corruption_distribution[nodeid] = actual_node_corrupted_samples / class_counts_by_nodeid[nodeid]
    return corruption_distribution


@register_partitioning()
def global_corruption_with_centrality_priority(
    dataset: SupervisedDataset,
    test: SupervisedDataset,
    partitions: TYPE_DATASET_PARTITIONING,
    graph: Graph,
    *args,
    p: float,
    corruption_target: int,
    **kwargs
) -> TYPE_DATASET_PARTITIONING:
    assert isinstance(dataset, CorruptedSupervisedDataset)
    corruption_distribution_by_nodeid = compute_corruption_distribution(
        graph.nodes_sort_by_neigbors_count(reverse=True),
        dataset,
        partitions,
        corruption_target,
        p
    )
    for nodeid, corruption_percentage in corruption_distribution_by_nodeid.items():
        node_corruptible_set = corruptible_indices(partitions[nodeid])
        corrupted_samples_indices = subsample_class_indices(
            dataset, node_corruptible_set, corruption_target, corruption_percentage
        )
        dataset.corrupt_in_place_by_index(corrupted_samples_indices)

    print_corruption_summary(dataset, partitions, corruption_target)

    return partitions


def print_corruption_summary(
    dataset: CorruptedSupervisedDataset,
    partitions: TYPE_DATASET_PARTITIONING,
    corruption_target: int
):
    num_classes = int(dataset.targets.max().item()) + 1
    for nodeid in partitions:
        for split, split_idxs in partitions[nodeid].items():
            idxs = torch.as_tensor(split_idxs, dtype=torch.long)
            if len(idxs) == 0:
                print(f"[node {nodeid}][{split}] empty")
                continue
            Y = dataset.targets[idxs]
            perc = torch.bincount(Y, minlength=num_classes).float() / len(Y) * 100
            perc_str = " ".join(f"{c}:{q:.1f}%" for c, q in enumerate(perc.tolist()))
            n_corrupted = int(dataset.is_corrupted[idxs].sum())
            n_target = int((Y == corruption_target).sum())
            print(
                f"[node {nodeid}][{split}] n={len(Y)} | {perc_str} | "
                f"corrupted={n_corrupted}/{n_target} of class {corruption_target}"
            )
