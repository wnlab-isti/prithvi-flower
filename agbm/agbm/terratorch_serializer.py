
from pathlib import Path

def serialize(config_path: str) -> str:
    """Serialize the TerraTorch configuration from a given config file.

    Args:
        config_path (str): Path to the TerraTorch configuration file.

    Returns:
        str: The serialized configuration content.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    return config_file.read_text()
