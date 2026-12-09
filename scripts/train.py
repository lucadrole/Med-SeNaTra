import sys
import os
from pathlib import Path

import torch
import lightning.pytorch as pl
from lightning.pytorch.cli import LightningCLI

def main():
    LightningCLI(
        pl.LightningModule,
        pl.LightningDataModule,
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_kwargs={"overwrite": True},
    )


if __name__ == "__main__":
    main()
