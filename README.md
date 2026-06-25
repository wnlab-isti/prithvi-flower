

RUN default config
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>
/bin/bash run-flower-terratorch.sh /Users/mattia/Data/crop_part/2parts/ /Users/mattia/ESSI_Git/prithvi-flower/ /Users/mattia/ESSI_Git/prithvi-flower/docker/Dockerfile-terraflwr-superexec

RUN with specific user and group id
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>  --username <USERNAME> --userid <USER_ID> --groupid <GROUP_ID>
/bin/bash run-flower-terratorch.sh /Users/mattia/Data/crop_part/2parts/ /Users/mattia/ESSI_Git/prithvi-flower/ /Users/mattia/ESSI_Git/prithvi-flower/docker/Dockerfile-terraflwr-superexec --username $(id -nu) --userid $(id -u) --groupid $(id -g)

RUN with GPU support
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>  --gpus <GPU1/all> --runtime <RUNTIME>
/bin/bash run-flower-terratorch.sh /Users/mattia/Data/crop_part/2parts/ /Users/mattia/ESSI_Git/prithvi-flower/ /Users/mattia/ESSI_Git/prithvi-flower/docker/Dockerfile-terraflwr-superexec --gpu '"device=0"' --gpu '"device=1"' --runtime nvidia

RUN WITH GPU support, specific user and group id
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>  --username <USERNAME> --userid <USER_ID> --groupid <GROUP_ID> --gpus <GPU1/all> --runtime <RUNTIME>
/bin/bash run-flower-terratorch.sh /Users/mattia/Data/crop_part/2parts/ /Users/mattia/ESSI_Git/prithvi-flower/ /Users/mattia/ESSI_Git/prithvi-flower/docker/Dockerfile-terraflwr-superexec --username $(id -nu) --userid $(id -u) --groupid $(id -g) --gpu '"device=0"' --gpu '"device=1"' --runtime nvidia

RUN WITH MORE CLIENTS
/bin/bash run-flower-terratorch.sh <DATA_PATH> <DOCKER_CONTEXT_PATH> <DOCKERFILE_PATH>  --clients <NUM_CLIENTS>
/bin/bash run-flower-terratorch.sh /Users/mattia/Data/crop_part/2parts/ /Users/mattia/ESSI_Git/prithvi-flower/ /Users/mattia/ESSI_Git/prithvi-flower/docker/Dockerfile-terraflwr-superexec --clients 3


cd prithvi-flower/
python -m terraflwr federated_training --output-file-path /home/ec2-user/model.pt --terratorch-config examples/multitemporalcrop/terratorch-config.yaml


## Testing Flower with Superlink, Supernodes, and Superexec plugins in Docker

From project prithvi-flower/agbm folder run:

```bash
/bin/bash run.sh
```
The script executes the steps described in "Adapted Quickstart Flower deployment with Superlink, Supernodes, and Superexec plugins in Docker" section. 

This will instantiate model, datamodule and trainer from the terratorch-config.yaml file.
The execution will then fail because the data folders are not present in the docker images.


### 📝 TODO
- [x] Find a way to provide the terratorch yaml config file via the "flwr run . local-deployment --stream" command and distribute the file
  to the client apps. This was implemented in the agbm code utilizing the launch_federated_training.py script.

```bash
python launch_federated_training.py -output-file-path /home/user/model.pt --terratorch-config ../terratorch_configs/terratorch-config.yaml
```

- [ ] Mount data folders to the docker images for tests.
- [ ] When building the datamodule in the cliet apps, we might need to change the data root value to point to the correct folder.
- [x] Find where terratorch logs are stored in the docker images (the logs are stored in client app containers, /app/trainresults/crop/ where trainresults and crop folder names are defined in the terratorch config file).


## Adapted Quickstart Flower deployment with Superlink, Supernodes, and Superexec plugins in Docker

Adapted from  https://flower.ai/docs/framework/docker/tutorial-quickstart-docker.html

### Configure Flower deployment with Superlink, Supernodes, and Superexec plugins.

```bash
docker network create --driver bridge flwr-network
```

```bash
docker run --rm \
      -p 9091:9091 -p 9092:9092 -p 9093:9093 \
      --network flwr-network \
      --name superlink \
      --detach \
      flwr/superlink:1.25.0 \
      --insecure \
      --isolation \
      process
```

```bash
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
```

```bash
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
```

From agbm folder

```bash
docker build --platform linux/amd64 -f superexec.Dockerfile -t flwr_superexec:0.0.1 .
```

```bash
docker run --rm \
    --network flwr-network \
    --name superexec-serverapp \
    --detach \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type serverapp \
    --appio-api-address superlink:9091
```

```bash
docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-1 \
    --detach \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-1:9094
```

```bash
docker run --rm \
    --network flwr-network \
    --name superexec-clientapp-2 \
    --detach \
    flwr_superexec:0.0.1 \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-2:9095
```

### Run Flower experiment with stream option

From agbm folder

```bash
flwr run . local-deployment --stream
```

### Clean up

```bash
docker stop $(docker ps -a -q --filter ancestor=flwr_superexec:0.0.1) \
   supernode-1 \
   supernode-2 \
   superlink
```   

```bash
docker network rm flwr-network
```

It might be necessary to run:

```bash
docker system prune
```