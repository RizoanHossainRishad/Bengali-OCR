"""Run PaddleOCR's native W&B metric logger while keeping checkpoints local."""
import runpy
import sys
from pathlib import Path


def main():
    # The training wrapper starts this child in the PaddleOCR checkout.
    sys.path.insert(0, str(Path.cwd()))
    from ppocr.utils.loggers import WandbLogger
    from tools import program

    class WandbMetricsLogger(WandbLogger):
        def log_model(self, is_best, prefix, metadata=None):
            # PaddleOCR writes the checkpoint before it calls this hook.
            pass

    program.WandbLogger = WandbMetricsLogger
    runpy.run_module("tools.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
