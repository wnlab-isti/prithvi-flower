import yaml
from pathlib import Path
import json


def serialize(file_path: str) -> str:
    with open(file_path, 'r', encoding='utf-8') as yml_file:
        data = yaml.safe_load(yml_file)

    return json.dumps(data, separators=(',', ':'))

def deserialize(serialized_config: str, output_path: str) -> None:

    data = json.loads(serialized_config)
    with open(output_path, 'w', encoding='utf-8') as yml_file:
        yaml.dump(data, yml_file, default_flow_style=False, sort_keys=False)

