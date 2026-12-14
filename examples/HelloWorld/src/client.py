from dengine.callbacks import PeriodicCallback
from dengine.scenarios.decentralized import DecAvgClient
from dengine.scenarios.decorators import register_client
from dengine.callbacks.decorators import register_callback


@register_client()
class CustomClient(DecAvgClient):
    def aggregation(self, messages):
        print(f"[{self.UUID}] aggregating {len(messages)} models")
        super().aggregation(messages)


@register_callback()
class CustomCallback(PeriodicCallback):
    def on_local_training_end(self, *args, **kwargs):
        print("Done!")
        return super().on_local_training_end(*args, **kwargs)
