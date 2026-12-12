import logging
from typing import Sequence, List
from datetime import timedelta
from pathlib import Path

from dengine import Depends
from dengine.scenarios.event_api.events import Event, ParallelEvent, Synchronization, LocalTraining
from dengine.bin.simulation import SimulationArguments, VerbosityLevel, load_engine
from dengine.scenarios.decentralized import DecAvgClient
from dengine.scenarios.event_api.remote_engine import RemoteClient
from dengine.scenarios.event_api.distributed_engine import DistributedEngine
from dengine.bin.serve import ServerSettings
from dengine import load_experiment_from_yamls
from dengine.scenarios.event_api.distributed_engine import get_remote_clients, get_local_clients

from pydantic_settings import SettingsConfigDict


class Settings(ServerSettings):
    peers_api_base_url: str = ""
    local_config: str = "config.yaml"

    model_config = SettingsConfigDict(
        env_file=".env.local",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def peers(self) -> List[str]:
        return [u.strip() for u in self.peers_api_base_url.split(",") if u.strip()]

    @property
    def local_config_path(self):
        local_config = Path(self.local_config)
        assert local_config.exists()
        return local_config


settings = Settings()


def create_engine() -> DistributedEngine[DecAvgClient]:
    engine = DistributedEngine[DecAvgClient](
        peers_api_base_url=settings.peers,
        raise_for_unknown_event=False,
    )

    @engine.start()
    def handle_engine_start():
        args = SimulationArguments(
            gpus=[-1], torch_num_threads=1, verbosity=VerbosityLevel.info,
            dataset_directory=settings.dengine_dataset_directory_path,
            dump_stdout=False,
            output_directory=settings.dengine_output_directory_path,
            resume_checkpoints=True,
            sanity_check=True,
            seed=123
        )
        config = load_experiment_from_yamls(
            files=[settings.local_config_path],
            overrides={"experiments_directory_root": settings.dengine_output_directory}
        )
        load_engine(args, config, engine)
        logging.info(f"[{engine.timestamp}] Initialized dEngine with")

    @engine.user_event(tag="health")
    def healthcheck(
        remote_clients: Sequence[RemoteClient] = Depends(get_remote_clients, depth=2),
        local_clients: Sequence[DecAvgClient] = Depends(get_local_clients)
    ):
        logging.info(
            f"[{engine.timestamp}] dEngine having access to "
            f"{len(local_clients)} local client(s) and "
            f"{len(remote_clients)} remote client(s)."
        )

    @engine.user_event(tag="local_train")
    def train(
        event: Event,
        remote_clients: Sequence[RemoteClient] = Depends(get_remote_clients, depth=2),
        local_clients: Sequence[DecAvgClient] = Depends(get_local_clients),
    ):
        training_events: Sequence[Event] = []
        synch_events: Sequence[Event] = []
        for _client in local_clients:
            training_events.append(
                LocalTraining(timestamp=event.timestamp + timedelta(seconds=1), client=_client.UUID)
            )
            synch_events.append(
                Synchronization(timestamp=event.timestamp + timedelta(seconds=1, microseconds=1), src=_client.UUID, destinations=None),
            )
        return [
            ParallelEvent(timestamp=synch_events[0].timestamp, events=synch_events, tag="PARALLEL_LOCAL_SYNCH", num_workers=len(local_clients)),
            ParallelEvent(timestamp=training_events[0].timestamp, events=training_events, tag="PARALLEL_LOCAL_TRAINING", num_workers=len(local_clients)),
        ]
    return engine
