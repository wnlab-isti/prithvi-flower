import logging
from lightning.pytorch.callbacks import Callback

logger = logging.getLogger(__name__)

class SimpleEpochLogger(Callback):
    def __init__(self, log_step_interval: int = 50):
        super().__init__()
        self.log_step_interval = log_step_interval

    def _get_loss_str(self, outputs) -> str:
        if outputs is None:
            return ""
        if isinstance(outputs, dict) and "loss" in outputs:
            loss_val = outputs["loss"]
            val = loss_val.item() if hasattr(loss_val, "item") else loss_val
            return f" - Loss: {val:.4f}"
        elif hasattr(outputs, "item"):
            return f" - Loss: {outputs.item():.4f}"
        return ""

    def on_train_epoch_start(self, trainer, pl_module):
        logger.info(f"Start Train Epoch {trainer.current_epoch}")

    def on_train_epoch_end(self, trainer, pl_module):
        logger.info(f"End Train Epoch {trainer.current_epoch}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.log_step_interval > 0 and (batch_idx + 1) % self.log_step_interval == 0:
            total_batches = trainer.num_training_batches
            loss_str = self._get_loss_str(outputs)
            logger.info(f"Train Epoch {trainer.current_epoch} - Step {batch_idx + 1}/{total_batches}{loss_str}")

    def on_validation_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"Start Val Epoch {trainer.current_epoch}")

    def on_validation_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"End Val Epoch {trainer.current_epoch}")

    def on_validation_batch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        if self.log_step_interval > 0 and (batch_idx + 1) % self.log_step_interval == 0:
            total_batches = trainer.num_val_batches[dataloader_idx] if trainer.num_val_batches else "?"
            loss_str = self._get_loss_str(outputs)
            logger.info(f"Val Epoch {trainer.current_epoch} - Step {batch_idx + 1}/{total_batches}{loss_str}")

    def on_test_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"Start test Epoch {trainer.current_epoch}")

    def on_test_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        logger.info(f"End Test Epoch {trainer.current_epoch}")

    def on_test_batch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        if self.log_step_interval > 0 and (batch_idx + 1) % self.log_step_interval == 0:
            total_batches = trainer.num_test_batches[dataloader_idx] if trainer.num_test_batches else "?"
            loss_str = self._get_loss_str(outputs)
            logger.info(f"Test Epoch {trainer.current_epoch} - Step {batch_idx + 1}/{total_batches}{loss_str}")
