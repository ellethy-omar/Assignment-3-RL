"""Step 3 of the assignment: the W&B "Quickstart" demo, run with our own API key.

The key is read from `.env` (variable WEIGHTS_BIASES_API_KEY, see example.env),
so it never appears in the source code or the git history.
"""
import os
import random

import wandb
from dotenv import load_dotenv

load_dotenv()
wandb.login(key=os.environ["WEIGHTS_BIASES_API_KEY"])

run = wandb.init(
    project="cmps458-a3-quickstart",
    config={"learning_rate": 0.02, "architecture": "CNN", "dataset": "CIFAR-100", "epochs": 10},
)

# Simulated training loop, exactly as in the official quickstart.
offset = random.random() / 5
for epoch in range(2, run.config.epochs):
    acc = 1 - 2 ** -epoch - random.random() / epoch - offset
    loss = 2 ** -epoch + random.random() / epoch + offset
    run.log({"acc": acc, "loss": loss})

run.finish()
