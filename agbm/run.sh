docker stop $(docker ps -a -q --filter ancestor=flwr_superexec:0.0.1) \
   supernode-1 \
   supernode-2 \
   superlink

docker network rm flwr-network

docker system prune -f





docker network create --driver bridge flwr-network
docker run --rm \
      -p 9091:9091 -p 9092:9092 -p 9093:9093 \
      --network flwr-network \
      --name superlink \
      --detach \
      flwr/superlink:1.25.0 \
      --insecure \
      --isolation \
      process \
      --grpc-max-message-length 2147483648
sleep 10
docker run --rm \
    -p 9094:9094 \
    --network flwr-network \
    --name supernode-1 \
    --detach \
    flwr/supernode:1.25.0  \
    --insecure \
    --superlink superlink:9092 \
    --node-config "partition-id=0 num-partitions=2" \
    --clientappio-api-address 0.0.0.0:9094 \
    --isolation process

docker run --rm \
    -p 9095:9095 \
    --network flwr-network \
    --name supernode-2 \
    --detach \
    flwr/supernode:1.25.0  \
    --insecure \
    --superlink superlink:9092 \
    --node-config "partition-id=1 num-partitions=2" \
    --clientappio-api-address 0.0.0.0:9095 \
    --isolation process

docker build --platform linux/amd64 -f superexec.Dockerfile -t flwr_superexec:0.0.1 .

docker run --rm \
    --network flwr-network \
    --name superexec-serverapp \
    --detach \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type serverapp \
    --appio-api-address superlink:9091
sleep 10
docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-1 \
    --detach \
    -v /Users/mattia/Data/crop_flower/:/data \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-1:9094

docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-2 \
    --detach \
    -v /Users/mattia/Data/crop_flower/:/data \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-2:9095
sleep 10

python launch_federated_training.py --terratorch-config ../terratorch_configs/terratorch-config.yaml

docker stop $(docker ps -a -q --filter ancestor=flwr_superexec:0.0.1) \
   supernode-1 \
   supernode-2 \
   superlink

docker network rm flwr-network

docker system prune -f

