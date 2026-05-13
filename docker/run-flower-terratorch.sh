#!/bin/bash

if [ "$#" -ne 1 ]
then
  echo "Syntax $0 <Data path>"
  exit 1
fi

datapath=$1
echo "Data path = $1"


# Build flower image
docker build -t "$(id -nu)/flower-terratorch:v1" \
    --build-arg userid="$(id -u)" --build-arg groupid="$(id -g)" --build-arg username="$(id -nu)"  \
    -f ./Dockerfile-flower-terratorch .

    
# Build control image
docker build -t "$(id -nu)/flower-terratorch-control:v1" \
    --build-arg userid="$(id -u)" --build-arg groupid="$(id -g)" --build-arg username="$(id -nu)" \
    -f ./Dockerfile-flower-terratorch-control .

# Create flwr network
docker network create --driver bridge flwr-network    
    
# Start superlink
docker container run --rm \
    --user $(id -u):$(id -g) \
    --network flwr-network \
    -v ${datapath}/Node-00:/Data \
    --detach \
    --name "$(id -nu)-superlink" \
    --entrypoint flower-superlink \
    "$(id -nu)/flower-terratorch:v1" \
    --insecure \
    --fleet-api-address 0.0.0.0:9092 \
    --control-api-address 0.0.0.0:9093

sleep 10

# Start supernode 1
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=5"' --runtime nvidia \
    --network flwr-network \
    -v ${datapath}/Node-01:/Data \
    --detach \
    --name "$(id -nu)-supernode1" \
    --entrypoint flower-supernode \
    "$(id -nu)/flower-terratorch:v1" \
    --insecure \
    --superlink "$(id -nu)-superlink:9092"

    
# Start supernode 2
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=1"' --runtime nvidia \
    --network flwr-network \
    -v ${datapath}/Node-02:/Data \
    --detach \
    --name "$(id -nu)-supernode2" \
    --entrypoint flower-supernode \
    "$(id -nu)/flower-terratorch:v1" \
    --insecure \
    --superlink "$(id -nu)-superlink:9092"
    

#Start supernode 3
docker container run --rm \
    --user $(id -u):$(id -g) \
    --gpus '"device=7"' --runtime nvidia \
    --network flwr-network \
    -v ${datapath}/Node-03:/Data \
    --detach \
    --name "$(id -nu)-supernode3" \
    --entrypoint flower-supernode \
    "$(id -nu)/flower-terratorch:v1" \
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
    "$(id -nu)/flower-terratorch-control:v1" \
    launch_federated_training.py --terratorch-config=./multicrop.yaml --output-file-path /Data/models/model-final.pt
    
    
