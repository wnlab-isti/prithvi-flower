#!/bin/bash

set -e
# Default values
datapath=""
dockercontext=""
dockerfile=""
username=""
userid=""
groupid=""
gpus=()
num_clients=2
runtime=""

usage() {
  echo "Syntax: $0 [options] <Data path> <Docker context> <Dockerfile>"
  echo "Options:"
  echo "  --username <username>   (default: empty)"
  echo "  --userid <userid>       (default: empty)"
  echo "  --groupid <groupid>     (default: empty)"
  echo "  --gpu <gpu>             (can be specified multiple times, e.g., 'all' or '\"device=0\"')"
  echo "  --runtime <runtime>     (e.g., 'nvidia')"
  echo "  --clients <number>      (default: 2)"
  exit 1
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --username) username="$2"; shift ;;
        --userid) userid="$2"; shift ;;
        --groupid) groupid="$2"; shift ;;
        --gpu) gpus+=("$2"); shift ;;
        --clients) num_clients="$2"; shift ;;
        --runtime) runtime="$2"; shift ;;
        -h|--help) usage ;;
        *) 
            if [ -z "$datapath" ]; then
                datapath="$1"
            elif [ -z "$dockercontext" ]; then
                dockercontext="$1"
            elif [ -z "$dockerfile" ]; then
                dockerfile="$1"
            else
                echo "Unknown parameter passed: $1"
                usage
            fi
            ;;
    esac
    shift
done

if [ -z "$datapath" ] || [ -z "$dockercontext" ] || [ -z "$dockerfile" ]; then
  echo "Error: Data path, Docker context, and Dockerfile are required."
  usage
fi

echo "Data path = $datapath"
echo "Docker context = $dockercontext"
echo "Dockerfile = $dockerfile"
echo "Username = $username"
echo "User ID = $userid"
echo "Group ID = $groupid"

user_group_argument=""
if [ -n "${userid}" ] && [ -n "${groupid}" ]; then user_group_argument="--user ${userid}:${groupid}"; fi


# Build flower image
build_args=""
if [ -n "$userid" ]; then build_args="$build_args --build-arg userid=${userid}"; fi
if [ -n "$groupid" ]; then build_args="$build_args --build-arg groupid=${groupid}"; fi
if [ -n "$username" ]; then build_args="$build_args --build-arg username=${username}"; fi

image_tag="terraflwr-superexec:v1"
if [ -n "$username" ]; then
    image_tag="${username}/${image_tag}"
fi

build_cmd="docker build --target terraflwr-superexec -t ${image_tag} --platform linux/amd64 ${build_args} -f ${dockerfile} ${dockercontext}"
echo ""
echo "Running: $build_cmd"
eval $build_cmd


controller_image_tag="terraflwr-controller:v1"
if [ -n "$username" ]; then
    controller_image_tag="${username}/${controller_image_tag}"
fi

controller_build_cmd="docker build -t ${controller_image_tag} --platform linux/amd64 ${build_args} -f ${dockerfile} ${dockercontext}"
echo ""
echo "Running: $controller_build_cmd"
eval $controller_build_cmd



# Create flwr network
docker network create --driver bridge flwr-network    
    
# Start superlink
echo ""
echo "Starting Superlink"
superlink_container_name="superlink"
if [ -n "$username" ]; then
    superlink_container_name="${username}-${superlink_container_name}"
fi

superlink_cmd="docker container run --rm \
    --network flwr-network \
    ${user_group_argument} \
    -e FLWR_HOME=/tmp/.flwr \
    -p 9091:9091 \
    -p 9092:9092 \
    -p 9093:9093 \
    --detach \
    --name \"${superlink_container_name}\" \
    flwr/superlink:1.28.0 \
    --insecure \
    --fleet-api-address 0.0.0.0:9092 \
    --control-api-address 0.0.0.0:9093 \
    --isolation process"

echo ""
echo "Running: $superlink_cmd"
eval $superlink_cmd

sleep 10

# Start supernodes
for i in $(seq 1 $num_clients); do
    echo ""
    echo "Starting supernode $i"
    supernode_container_name="supernode-$i"
    if [ -n "$username" ]; then
        supernode_container_name="${username}-${supernode_container_name}"
    fi
    supernode_cmd="docker container run --rm \
        --network flwr-network \
        ${user_group_argument} \
        -e FLWR_HOME=/tmp/.flwr \
        --detach \
        --name \"${supernode_container_name}\" \
        flwr/supernode:1.28.0 \
        --insecure \
        --superlink ${superlink_container_name}:9092 \
        --clientappio-api-address 0.0.0.0:9094 \
        --isolation process"

    echo ""
    echo "Running: $supernode_cmd"
    eval $supernode_cmd

    sleep 5
done


#Start SuperExec Server
superlink_superexec_container_name="superexec-serverapp"
if [ -n "$username" ]; then
    superlink_superexec_container_name="${username}-${superlink_superexec_container_name}"
fi
echo ""
echo "Starting SuperExec Server"
superexec_srv_cmd="docker run --rm \
    --network flwr-network \
    ${user_group_argument} \
    -v ${datapath}/Node-00:/data \
    --name ${superlink_superexec_container_name} \
    --detach \
    ${image_tag} \
    --insecure \
    --plugin-type serverapp \
    --appio-api-address ${superlink_container_name}:9091"

echo ""
echo "Running: $superexec_srv_cmd"
eval $superexec_srv_cmd

sleep 5

# Start SuperExec Clients
for i in $(seq 1 $num_clients); do
    echo ""
    echo "Starting SuperExec Client $i"
    supernode_superexec_container_name="superexec-clientapp-$i"
    if [ -n "$username" ]; then
        supernode_superexec_container_name="${username}-${supernode_superexec_container_name}"
    fi
    supernode_container_name="supernode-$i"
    if [ -n "$username" ]; then
        supernode_container_name="${username}-${supernode_container_name}"
    fi
    gpu_arg=""
    runtime_arg=""
    if [ ${#gpus[@]} -gt 0 ]; then
        gpu_idx=$(( (i - 1) % ${#gpus[@]} ))
        gpu_arg="--gpus ${gpus[$gpu_idx]}"
        if [ -n "$runtime" ]; then
            runtime_arg="--runtime $runtime"
        fi
    fi
    node_dir=$(printf "Node-%02d" $i)
    superexec_cli_cmd="docker run --rm \
        ${user_group_argument} \
        ${gpu_arg} \
        ${runtime_arg} \
        --network flwr-network \
        -v ${datapath}/${node_dir}:/data \
        --name ${supernode_superexec_container_name} \
        --detach \
        ${image_tag} \
        --insecure \
        --plugin-type clientapp \
        --appio-api-address ${supernode_container_name}:9094"

    echo ""
    echo "Running: $superexec_cli_cmd"
    eval $superexec_cli_cmd

    sleep 5
done


echo ""
echo "Waiting 60 seconds for starting control"

sleep 15
# Start control
echo ""
echo "Starting Control"
control_container_name="terraflwr-control"
if [ -n "$username" ]; then
    control_container_name="${username}-${control_container_name}"
fi


superlinkdeployment="local-deployment"
if [ -n "$username" ]; then
    superlinkdeployment="${superlinkdeployment}-user"
fi

control_cmd="docker container run  --rm \
    ${user_group_argument} \
    --network flwr-network \
    --detach \
    --name \"${control_container_name}\" \
    ${controller_image_tag} \
    federated_training --output-file-path ./model.pt --terratorch-config examples/multitemporalcrop/terratorch-config.yaml --superlink ${superlinkdeployment}"

echo ""
echo "Running: $control_cmd"
eval $control_cmd
