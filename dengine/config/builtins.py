"""
This script does not belong to you! It has been auto-generated with:
```
python bin/update_built_in.py
```

⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⣠⣤⣤⣤⡴⠟⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⢠⣄⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⡿⠋⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⢈⣿⣇⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠘⣿⡏⠀⠀⣤⣶⣿⣿⣿⣿⣿⣿⣿⣄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⢻⡇⠀⠀⠉⠉⠙⣿⣿⣿⣿⣿⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⢸⣇⠀⠀⠀⠀⢠⣿⣿⣿⣿⣿⣿⣿⣿⣇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⢸⣿⠀⠀⠀⠀⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⣼⣿⣦⣤⣶⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⠀⠀⠀⠀⠀⠀⠀⠀⣰⣾⣷⣦⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⢻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡏⠀⠀⠀⠀⣀⠀⠀⠀⢿⣿⣿⣿⣧⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⢸⣿⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡄⠀⠀⠀⠀⣿⡆⠀⠀⠈⣿⣿⣿⣿⣿⣦⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⢸⣿⠸⠿⠛⠹⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠀⠹⣿⡀⠀⢀⣿⣿⣿⣿⣿⣿⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠘⣿⠀⠀⠀⠀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠸⣿⣿⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⣿⡄⠀⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣧⠀⠀⠀⠈⢿⡟⠛⢻⣿⣿⣿⣿⣿⣿⣿⠏⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⢻⡇⠀⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠀⠀⠀⠀⢸⣇⠀⠈⣿⣿⣿⣿⣿⣿⠋⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⢸⡇⠀⠀⠀⣼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣧⡀⠀⠀⠀⣿⡀⠀⣿⣿⣿⣿⣿⣿⣦⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⡇⠀⠀⢠⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣄⠀⠀⠸⣧⠀⢻⣿⣿⣿⣿⣿⡙⠧⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⣿⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⠀⠀⢻⡆⢸⣿⣿⣿⠿⠿⢿⣿⣆⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⣿⠀⠀⢼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⢿⡀⠹⣿⡇⠀⠀⠈⣿⣿⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⣤⣿⣿⣷⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣟⣋⣤⣀⣼⣷⣤⣿⣿⣤⣤⣄⣼⣿⣧⣤⣤⣤⡀⠀⠀⠀⠀⠀⠀
⠀⢀⣼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⡄⠀⠀⠀⠀
⢰⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣶⣄⠀⠀⠀
⠈⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡄
"""


import sys
from pathlib import Path
import dengine


def get_config(name: str, default_path: str = ""):
    target = Path(sys.prefix) / f'share/dengine/configs/{name}'
    if target.exists():
        return target

    target = Path(sys.prefix) / f'local/share/dengine/configs/{name}'
    if target.exists():
        return target

    root_path = Path(dengine.__file__).parent.parent
    return root_path / default_path


class BUILTINS:

    class CORE:

        class CLIENT:
            CLIENT_DECAVG_ADAM = get_config('client_decavg_adam.yml', 'configs/core/client/client_decavg_adam.yml')
            CLIENT_DECAVG_SELF_ADAM = get_config('client_decavg_self_adam.yml', 'configs/core/client/client_decavg_self_adam.yml')
            CLIENT_DECAVG_SELF_WEIGHTED_ADAM = get_config('client_decavg_self_weighted_adam.yml', 'configs/core/client/client_decavg_self_weighted_adam.yml')
            CLIENT_DECAVG_SGD = get_config('client_decavg_sgd.yml', 'configs/core/client/client_decavg_sgd.yml')
        CORE = get_config('core.yml', 'configs/core/core.yml')
        CORE_CENTRALIZED = get_config('core_centralized.yml', 'configs/core/core_centralized.yml')

        class DATASETS:
            CIFAR10 = get_config('cifar10.yml', 'configs/core/datasets/cifar10.yml')
            CIFAR100 = get_config('cifar100.yml', 'configs/core/datasets/cifar100.yml')
            CIFAR10_FAST = get_config('cifar10_fast.yml', 'configs/core/datasets/cifar10_fast.yml')
            MNIST = get_config('mnist.yml', 'configs/core/datasets/mnist.yml')
            MNIST_REDUCED = get_config('mnist_reduced.yml', 'configs/core/datasets/mnist_reduced.yml')

        class GRAPH:
            BA_MEDIUM = get_config('ba_medium.yml', 'configs/core/graph/ba_medium.yml')
            BA_SMALL = get_config('ba_small.yml', 'configs/core/graph/ba_small.yml')
            CENTRALIZED_GRAPH = get_config('centralized_graph.yml', 'configs/core/graph/centralized_graph.yml')
            COMPLETE_GRAPH_MEDIUM = get_config('complete_graph_medium.yml', 'configs/core/graph/complete_graph_medium.yml')
            ER_MEDIUM = get_config('er_medium.yml', 'configs/core/graph/er_medium.yml')
            ER_SMALL = get_config('er_small.yml', 'configs/core/graph/er_small.yml')
            STAR = get_config('star.yml', 'configs/core/graph/star.yml')
            STAR_51 = get_config('star_51.yml', 'configs/core/graph/star_51.yml')
            STAR_MEDIUM = get_config('star_medium.yml', 'configs/core/graph/star_medium.yml')
            STAR_SMALL = get_config('star_small.yml', 'configs/core/graph/star_small.yml')

        class PARTITIONING:
            IID = get_config('iid.yml', 'configs/core/partitioning/iid.yml')
            IID_BALANCED_EXCLUDE_HUB = get_config('iid_balanced_exclude_hub.yml', 'configs/core/partitioning/iid_balanced_exclude_hub.yml')
            IID_NONIID_HUB = get_config('iid_noniid_hub.yml', 'configs/core/partitioning/iid_noniid_hub.yml')
            NONIID = get_config('noniid.yml', 'configs/core/partitioning/noniid.yml')

        class SCENARIOS:
            CENTRALIZED = get_config('centralized.yml', 'configs/core/scenarios/centralized.yml')
            DECENTRALIZED_HETEROGENOUS = get_config('decentralized_heterogenous.yml', 'configs/core/scenarios/decentralized_heterogenous.yml')
            DECENTRALIZED_HOMOGENOUS = get_config('decentralized_homogenous.yml', 'configs/core/scenarios/decentralized_homogenous.yml')
            FEDERATED = get_config('federated.yml', 'configs/core/scenarios/federated.yml')
