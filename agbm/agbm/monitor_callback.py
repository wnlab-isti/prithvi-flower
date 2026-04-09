import logging
from lightning.pytorch.callbacks import Callback

logger = logging.getLogger(__name__)

class SimpleEpochLogger(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        logger.info(f"Start Train Epoch {trainer.current_epoch}")

    def on_train_epoch_end(self, trainer, pl_module):
        logger.info(f"End Train Epoch {trainer.current_epoch}")

    def on_validation_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"Start Val Epoch {trainer.current_epoch}")

    def on_validation_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"End Val Epoch {trainer.current_epoch}")

    def on_test_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"Start test Epoch {trainer.current_epoch}")

    def on_test_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"End Test Epoch {trainer.current_epoch}")
