import torch

from dengine.graph import NXGraph
from .corruption import CorruptedSupervisedDataset, global_corruption_with_centrality_priority


def test_corruption_prioritizes_the_hub():
    # Nodes 0 and 1 each own a 9. Only the hub (1) should receive the image of the 4.
    graph = NXGraph(experiment_cfg=None, nx_class="path_graph", n=3)
    partitions = {str(i): {"train": [i], "validation": []} for i in range(3)}
    dataset = CorruptedSupervisedDataset(
        data=torch.tensor([0, 0, 255], dtype=torch.uint8).view(3, 1, 1, 1),
        targets=torch.tensor([9, 9, 4]), alpha=1., collateral_label=4, use_cache=True
    )

    global_corruption_with_centrality_priority(dataset, None, partitions, graph, p=.5, corruption_target=9)

    assert dataset.is_corrupted.tolist() == [False, True, False]
    assert dataset[1][0].item() == 255
    assert dataset.targets.tolist() == [9, 9, 4]
