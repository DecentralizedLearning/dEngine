import os
import argparse
import json
from pathlib import Path

import httpx
import yaml

SERVER = os.environ.get("DENGINE_API_BASE_URL", "http://localhost:8000") + "/simulation"


def _read_config(path):
    with open(path) as f:
        if Path(path).suffix.lower() == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
    return data


def load(args):
    config = {}
    for path in args.configs:
        config.update(_read_config(path))
    httpx.post(f"{SERVER}/engine/load", json=config, timeout=None).raise_for_status()
    print("ok")


def peers_add(args):
    engines = [{"url": u} for u in args.urls.split(",")]
    httpx.post(f"{SERVER}/engine/peers", json={"engines": engines}).raise_for_status()
    print("ok")


def _main():
    parser = argparse.ArgumentParser(prog="dengine")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("load")
    p.add_argument("configs", nargs="+", help="JSON or YAML config files, merged in order")
    p.set_defaults(func=load)

    peers = sub.add_parser("peers").add_subparsers(required=True)
    p = peers.add_parser("add")
    p.add_argument("urls")
    p.set_defaults(func=peers_add)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    _main()
