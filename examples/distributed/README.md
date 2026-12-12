# Local distributed deployment

This folder runs a small dEngine network on your machine with Docker Compose.
Five peers each run `dengine-serve` and are wired into a tree. Only the root
peer is published to the host: you send requests to it, and it forwards them
down the tree.

```
        peer-entrypoint   ← localhost:8001
         /           \
     peer-1         peer-2
       |               |
     peer-3         peer-4
```

On startup, every peer loads the experiment in [`config.json`](./config.json)
(MNIST, one `TinyCNN` client per peer) and registers its children as remote
peers.

## Quick start

```bash
docker compose up --build
```

The first start takes a few minutes: the image is built and MNIST is
downloaded into `volumes/dEngine-datasets`. Peers come up leaves first, since
each one waits for its children to pass their health check.

## Query the network directly

```bash
# Clients of the whole network
curl http://localhost:8000/simulation/client/all

# Limit how far the request travels: 0 = this peer only, 1 = + its children, ...
curl "http://localhost:8000/simulation/client/all?depth=1"

# Remote peers registered on the entrypoint
curl http://localhost:8000/simulation/engine/peers

# Prints the available clients in the network
curl -X POST 'http://localhost:8000/simulation/event/new' \
  -H 'Content-Type: application/json' \
  -d '[{"tag": "health"}]'

```

> [!WARNING]
> Without `depth`, the request floods the network: each peer forwards it to
> all of its peers and does not track which ones it has already visited. On a
> topology with a cycle the request never returns. Set `depth` to bound it
> whenever the topology is not a tree. Even then, a peer reachable through more
> than one path has its clients listed more than once.

The full API is documented at <http://localhost:8000/docs>.
