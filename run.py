"""Run one of the two BeliefBank experiments with a local Ollama model."""

import argparse
import json
import random

from models.loco.evaluator import Evaluator
from models.loco.model import QA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval_ollama.json")
    parser.add_argument("--model", help="Override the configured Ollama model tag.")
    parser.add_argument(
        "--deduction", action="store_true", help="Evaluate forward and converse deductions."
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as file:
        config = json.load(file)
    random.seed(1337)
    model = QA(args.model or config["model"])
    Evaluator(model, config).run_eval(deduction=args.deduction)


if __name__ == "__main__":
    main()
