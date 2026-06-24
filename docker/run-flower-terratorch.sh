#!/bin/bash

if [ "$#" -ne 1 ]
then
  echo "Syntax $0 <Data path>"
  exit 1
fi

datapath=$1
echo "Data path = $1"


superexecimage=""

# Create flwr network
docker network create --driver bridge flwr-network    
    
# Start superlink
docker container run --rm \
    --network flwr-network \
    -v ${datapath}/Node-00:/Data \
    --detach \
    --name "superlink" \
    flwr/superlink:1.28.0 \
    --insecure \
    --fleet-api-address 0.0.0.0:9092 \
    --control-api-address 0.0.0.0:9093

sleep 10

# Start supernode 1
docker container run --rm \
#    --gpus '"device=5"' --runtime nvidia \
    --network flwr-network \
    -v ${datapath}/Node-01:/Data \
    --detach \
    --name "supernode-1" \
    flwr/supernode:1.28.0 \
    --insecure \
    --superlink superlink:9092 \
    --node-config "partition-id=0 num-partitions=2" \
    --clientappio-api-address 0.0.0.0:9094 \
    --isolation process

sleep 10

# Start supernode 2
docker container run --rm \
#    --gpus '"device=5"' --runtime nvidia \
    --network flwr-network \
    -v ${datapath}/Node-02:/Data \
    --detach \
    --name "supernode-2" \
    flwr/supernode:1.28.0 \
    --insecure \
    --superlink superlink:9092 \
    --node-config "partition-id=1 num-partitions=2" \
    --clientappio-api-address 0.0.0.0:9094 \
    --isolation process


sleep 10

#Start SuperExec Server
docker run --rm \
    --network flwr-network \
    --name superexec-serverapp \
    --detach \
    ${superexecimage} \
    --insecure \
    --plugin-type serverapp \
    --appio-api-address superlink:9091


#Start SuperExec Client 1

docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-1 \
    --detach \
    ${superexecimage} \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-1:9094

#Start SuperExec Client 2
docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-2 \
    --detach \
    ${superexecimage} \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-2:9094


# Start control
#docker container run  --rm \
#    --user $(id -u):$(id -g) \
#    --network flwr-network \
#    --detach \
#    --name "$(id -nu)-control" \
#    --entrypoint python \
#    "$(id -nu)/flower-terratorch-control:v1" \
#    launch_federated_training.py --terratorch-config=./multicrop.yaml --output-file-path /Data/models/model-final.pt
    
    
