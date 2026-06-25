#!/bin/bash

echo "Cleaning up containers..."

# Array of container prefixes to remove
PREFIXES=(
    "superlink"
    "supernode"
    "superexec"
    "terraflwr-control"
)

for prefix in "${PREFIXES[@]}"; do
    # Find all containers (both running and stopped) that match the prefix
    containers=$(docker ps -aq --filter "name=^${prefix}")
    
    if [ -n "$containers" ]; then
        echo "Stopping and removing containers with prefix: ${prefix}"
        docker rm -f $containers
    else
        echo "No containers found with prefix: ${prefix}"
    fi
done

echo "Removing flwr-network..."
# Remove network, ignoring errors if it doesn't exist
docker network remove flwr-network 2>/dev/null || true

echo "Cleanup complete!"
