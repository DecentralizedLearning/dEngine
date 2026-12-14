from dengine.scenarios.decentralized import VanillaDecentralizedSynch
from dengine.scenarios.decorators import register_scenario


@register_scenario()
class CustomScenario(VanillaDecentralizedSynch):
    def on_communication_round_end(self, round_idx: int):
        print(f"Communication round {round_idx} completed")
