#!/bin/bash


# Stop superlink
docker container stop "$(id -nu)-superlink"

# Stop supernode1
docker container stop "$(id -nu)-supernode1"

# Stop supernode2
docker container stop "$(id -nu)-supernode2"

# Stop supernode3
docker container stop "$(id -nu)-supernode3"

# Stop control
docker container stop "$(id -nu)-control" 

# Remove flwr-network
docker network remove flwr-network
