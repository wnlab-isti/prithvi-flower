import yaml
from lightning.pytorch.cli import LightningCLI

cli = LightningCLI(
    model_class=None,       # ignored because we load from config
    datamodule_class=None,  # ignored
    run=False,              # do not start training
    parser_kwargs={"default_config_files": ["terratorch-config.yaml"]},
)

model = cli.model
print(f"Model: {model}")
datamodule = cli.datamodule
trainer = cli.trainer


