"""Recompute factual metrics from complete Silver logs without querying Ollama."""

import ast
import csv
from pathlib import Path
from statistics import mean

from dataset.beliefbank import get_dataset
from models.loco.evaluator import Evaluator
from models.loco.prompts import FORMATS, parse_label


def score_log(path, silver):
    """Check prompt order and saved labels before scoring each format."""
    model = path.stem.split("_", 2)[2]
    gold = [entry["belief"] for entry in silver]
    with path.open(encoding="utf-8") as log:
        for fmt, spec in FORMATS.items():
            affirmative, negated = [], []
            for entry in silver:
                line = log.readline()
                if not line:
                    raise ValueError(f"{path}: incomplete Silver log")
                prompt, raw, label, neg_prompt, neg_raw, neg_label = ast.literal_eval(line)
                for key, question, answer, saved in (
                    ("fact", prompt, raw, label),
                    ("negated_fact", neg_prompt, neg_raw, neg_label),
                ):
                    expected = spec["prompt"].format(fact=entry[key])
                    if question != expected or saved != parse_label(answer, fmt):
                        raise ValueError(f"{path}: mismatch in format {fmt} at {expected!r}")
                affirmative.append(label)
                negated.append(neg_label)

            scores = Evaluator.score_facts({
                "ground_beliefs": gold,
                "beliefs": affirmative,
                "negated_beliefs": negated,
            })
            yield {"model": model, "prompt": fmt, **scores}

        if log.read().strip():
            raise ValueError(f"{path}: unexpected extra rows")


def save(name, rows):
    path = Path("results") / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    facts, _ = get_dataset()
    rows, averages = [], []
    for path in sorted(Path(".").glob("outputs_*.log")):
        scores = list(score_log(path, facts["silver"]))
        model = scores[0]["model"]
        if any(row["model"] == model for row in averages):
            raise ValueError(f"Multiple logs for {model}. Keep one complete log per model.")

        rows.extend(scores)
        averages.append({
            "model": model,
            **{
                key: mean(row[key] for row in scores)
                for key in scores[0]
                if key not in ("model", "prompt")
            },
        })

    if not rows:
        raise FileNotFoundError("No outputs_*.log found in the project directory")
    save("silver_factual.csv", rows)
    save("silver_factual_means.csv", averages)


if __name__ == "__main__":
    main()
