#!/bin/bash



# Build superlink image
docker build -t "$(id -nu)/prithvi-flower-superlink:v1" \
    --build-arg userid="$(id -u)" --build-arg groupid="$(id -g)" --build-arg username="$(id -nu)"  \
    -f /home/paolobaronti/raid/my-projects/PrithviFlower/Context/Dockerfile-superlink .

# Build supernode image
docker build -t "$(id -nu)/prithvi-flower-supernode:v1" \
    --build-arg userid="$(id -u)" --build-arg groupid="$(id -g)" --build-arg username="$(id -nu)" \
    -f /home/paolobaronti/raid/my-projects/PrithviFlower/Context/Dockerfile-supernode-watchdog .
    
# Build control image
docker build -t "$(id -nu)/prithvi-flower-control:v1" \
    --build-arg userid="$(id -u)" --build-arg groupid="$(id -g)" --build-arg username="$(id -nu)" \
    -f /home/paolobaronti/raid/my-projects/PrithviFlower/Context/Dockerfile-control .

# Create flwr network
docker network create --driver bridge flwr-network    
    
# Start superlink
docker container run --rm \
    --user $(id -u):$(id -g) \
    -p 9093:9093 -p 9092:9092 \
    --network flwr-network \
    -v /raid/home/paolobaronti/my-projects/PrithviFlower/Data/mtcc/Node-00:/Data \
    --detach \
    --name "$(id -nu)-superlink" \
    "$(id -nu)/prithvi-flower-superlink:v1" \
    --insecure \
    --fleet-api-address 0.0.0.0:9092 \
    --control-api-address 0.0.0.0:9093

sleep 10

# Start supernode 1
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=1"' --runtime nvidia \
    --network flwr-network \
    -v /raid/home/paolobaronti/my-projects/PrithviFlower/Data/mtcc/Node-04:/Data \
    --detach \
    --name "$(id -nu)-supernode1" \
    "$(id -nu)/prithvi-flower-supernode:v1" \
    --insecure \
    --superlink "$(id -nu)-superlink:9092"

    
# Start supernode 2
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=4"' --runtime nvidia \
    --network flwr-network \
    -v /raid/home/paolobaronti/my-projects/PrithviFlower/Data/mtcc/Node-05:/Data \
    --detach \
    --name "$(id -nu)-supernode2" \
    "$(id -nu)/prithvi-flower-supernode:v1" \
    --insecure \
    --superlink "$(id -nu)-superlink:9092"

    
#Start supernode 3
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=6"' --runtime nvidia \
    --network flwr-network \
    -v /raid/home/paolobaronti/my-projects/PrithviFlower/Data/mtcc/Node-06:/Data \
    --detach \
    --name "$(id -nu)-supernode3" \
    "$(id -nu)/prithvi-flower-supernode:v1" \
    --insecure \
    --superlink "$(id -nu)-superlink:9092"
    
sleep 10

# Start control
docker container run  --rm \
    --user $(id -u):$(id -g) \
    --network flwr-network \
    --detach \
    --name "$(id -nu)-control" \
    --entrypoint python \
    "$(id -nu)/prithvi-flower-control:v1" \
    launch_federated_training.py --terratorch-config=./multicrop.yaml

