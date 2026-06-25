#!/bin/bash

# Stop superlink
docker container stop "superlink"

# Stop supernode1
docker container stop "supernode-1"

# Stop supernode2
docker container stop "supernode-2"

docker container stop "supernode-3"

# Stop Server SuperExec
docker container stop "superexec-serverapp"

# Stop Client 1 SuperExec
docker stop "superexec-clientapp-1"

# Stop Client 2 SuperExec
docker stop "superexec-clientapp-2"

docker stop "superexec-clientapp-3"

docker stop "terraflwr-control"

# Remove flwr-network
docker network remove flwr-network
