import unittest

from terraflwr.app.task import _get_cli
from terraflwr.utils.terratorch_serializer import serialize


class TestConfig(unittest.TestCase):
    def test_cli_creation(self):
        serialized_config = serialize("examples/multitemporalcrop/terratorch-config.yaml")
        cli = _get_cli(serialized_config=serialized_config)


if __name__ == '__main__':
    unittest.main()