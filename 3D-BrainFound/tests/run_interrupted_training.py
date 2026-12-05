"""Stop training after one completed epoch for resume testing."""

from brainfound.training.trainer import Trainer
from scripts.train import main


original_write_history = Trainer._write_history


def write_history_and_stop(self):

    original_write_history(self)

    if self.current_epoch == 1:
        self.exit_training = True

        if self.is_main_process:
            print(
                "VERIFICATION: stopping after epoch 1",
                flush=True,
            )


Trainer._write_history = write_history_and_stop


if __name__ == "__main__":
    main()
