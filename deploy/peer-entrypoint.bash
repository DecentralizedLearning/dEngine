#!/bin/bash
set -m
dengine-serve &
until curl -fsS localhost:8000/health; do sleep 5; done
dengine-client load "${DENGINE_CONFIG:-config.json}"
dengine-client peers add ${PEERS_API_BASE_URL}
fg
