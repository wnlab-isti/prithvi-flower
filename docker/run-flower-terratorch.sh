#!/bin/bash

# Default values
datapath=""
username=""
userid=""
groupid=""
gpus=()

usage() {
  echo "Syntax: $0 [options] <Data path>"
  echo "Options:"
  echo "  --username <username>   (default: empty)"
  echo "  --userid <userid>       (default: empty)"
  echo "  --groupid <groupid>     (default: empty)"
  echo "  --gpu <gpu>             (can be specified multiple times, e.g., 'all' or '\"device=0\"')"
  exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --username) username="$2"; shift ;;
        --userid) userid="$2"; shift ;;
        --groupid) groupid="$2"; shift ;;
        --gpu) gpus+=("$2"); shift ;;
        -h|--help) usage ;;
        *) 
            if [ -z "$datapath" ]; then
                datapath="$1"
            else
                echo "Unknown parameter passed: $1"
                usage
            fi
            ;;
    esac
    shift
done

if [ -z "$datapath" ]; then
  echo "Error: Data path is required."
  usage
fi

echo "Data path = $datapath"
echo "Username = $username"
echo "User ID = $userid"
echo "Group ID = $groupid"



# Build flower image
build_args=""
if [ -n "$userid" ]; then build_args="$build_args --build-arg userid=${userid}"; fi
if [ -n "$groupid" ]; then build_args="$build_args --build-arg groupid=${groupid}"; fi
if [ -n "$username" ]; then build_args="$build_args --build-arg username=${username}"; fi

image_tag="terraflwr-superexec:v1"
if [ -n "$username" ]; then
    image_tag="${username}/${image_tag}"
fi

build_cmd="docker build -t ${image_tag} --platform linux/amd64 ${build_args} -f ./Dockerfile-terraflwr-superexec ."
echo "Running: $build_cmd"
$build_cmd

# Create flwr network
docker network create --driver bridge flwr-network    
    
# Start superlink
docker container run --rm \
    --network flwr-network \
    -p 9091:9091 \
    -p 9092:9092 \
    -p 9093:9093 \
    --detach \
    --name "superlink" \
    flwr/superlink:1.28.0 \
    --insecure \
    --fleet-api-address 0.0.0.0:9092 \
    --control-api-address 0.0.0.0:9093

sleep 10

# Start supernode 1
docker container run --rm \
    --network flwr-network \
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
    --network flwr-network \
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
    -v ${datapath}/Node-00:/data \
    --name superexec-serverapp \
    --detach \
    ${image_tag} \
    --insecure \
    --plugin-type serverapp \
    --appio-api-address superlink:9091


#Start SuperExec Client 1

gpu_arg_1=""
if [ ${#gpus[@]} -gt 0 ]; then
    gpu_arg_1="--gpus ${gpus[0]}"
fi

docker run --rm \
    ${gpu_arg_1} \
    --network flwr-network \
    -v ${datapath}/Node-01:/data \
    --name superexec-clientapp-1 \
    --detach \
    ${image_tag} \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-1:9094

#Start SuperExec Client 2
gpu_arg_2=""
if [ ${#gpus[@]} -gt 1 ]; then
    gpu_arg_2="--gpus ${gpus[1]}"
elif [ ${#gpus[@]} -eq 1 ]; then
    gpu_arg_2="--gpus ${gpus[0]}"
fi

docker run --rm \
    ${gpu_arg_2} \
    --network flwr-network \
    -v ${datapath}/Node-02:/data \
    --name superexec-clientapp-2 \
    --detach \
    ${image_tag} \
    --insecure \
    --plugin-type clientapp \
    --appio-api-address supernode-2:9094


# Start control
#user_arg=""
#if [ -n "$userid" ] && [ -n "$groupid" ]; then user_arg="--user ${userid}:${groupid}"; fi
#
#control_name="control"
#if [ -n "$username" ]; then control_name="${username}-control"; fi
#
#control_image="flower-terratorch-control:v1"
#if [ -n "$username" ]; then control_image="${username}/${control_image}"; fi
#
#docker container run  --rm \
#    ${user_arg} \
#    --network flwr-network \
#    --detach \
#    --name "${control_name}" \
#    --entrypoint python \
#    "${control_image}" \
#    launch_federated_training.py --terratorch-config=./multicrop.yaml --output-file-path /Data/models/model-final.pt
    
    
