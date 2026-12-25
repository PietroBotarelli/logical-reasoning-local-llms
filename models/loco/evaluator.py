"""Collect paired Silver responses and evaluate factual and logical consistency."""

from datetime import datetime
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset.beliefbank import get_dataset
from models.loco.prompts import (
    DEFAULT_PROMPT_FORMAT,
    FORMATS,
    postprocess_answers,
    preprocess_batch,
)
from scripts.experiments.deduction import run_deductions
from utils.eval import Metrics


class Evaluator:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        name = model.tag.replace("/", "_").replace(":", "-")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.path_outputs_log = Path(f"outputs_{stamp}_{name}.log")

    def prepare_data(self):
        facts, constraints = get_dataset()
        batch_size = self.config["batch_size"]
        return {
            "facts": {name: DataLoader(rows, batch_size=batch_size) for name, rows in facts.items()},
            "constraints": DataLoader(constraints, batch_size=batch_size),
        }

    def run_eval(self, deduction=False):
        data = self.prepare_data()
        if deduction:
            return run_deductions(self, data)

        print(f"Writing BeliefBank answers to {self.path_outputs_log}")
        for prompt_idx in FORMATS:
            self.score(data, "silver", prompt_idx)

    def _query(self, statements, prompt_idx):
        prompts = preprocess_batch(statements, prompt_idx)
        answers = self.model.infer_fact(prompts)
        raw, labels = postprocess_answers(prompts, answers, prompt_idx)
        return prompts, raw, labels

    def get_beliefs_facts(self, facts, prompt_idx=DEFAULT_PROMPT_FORMAT):
        """Keep flat labels for factual scores and index them by subject for logical scores."""
        print(f"\n[-] Querying facts for prompt {prompt_idx}...")
        affirmative, negated, gold = [], [], []
        model_beliefs, negated_beliefs, silver = {}, {}, {}
        batches = tqdm(facts) if self.config.get("verbose") else facts

        with self.path_outputs_log.open("a", encoding="utf-8") as log:
            for batch in batches:
                # The order of these two calls determines the per-prompt seeds.
                positive = self._query(batch["fact"], prompt_idx)
                negative = self._query(batch["negated_fact"], prompt_idx)
                for row in zip(*positive, *negative, strict=True):
                    log.write(f"{row}\n")
                log.flush()

                labels, neg_labels = positive[2], negative[2]
                expected = batch["belief"].tolist()
                affirmative.extend(labels)
                negated.extend(neg_labels)
                gold.extend(expected)
                for i, subject in enumerate(batch["subject"]):
                    key = batch["predicate"][i]
                    model_beliefs.setdefault(subject, {})[key] = labels[i]
                    negated_beliefs.setdefault(subject, {})[key] = neg_labels[i]
                    silver.setdefault(subject, {})[key] = expected[i]

        print("\n[-] Distribution:")
        print(f'# "{FORMATS[prompt_idx]["label"]}": {sum(affirmative)}\n# total: {len(affirmative)}')
        return {
            "beliefs": affirmative,
            "negated_beliefs": negated,
            "ground_beliefs": gold,
            "dict_beliefs": model_beliefs,
            "dict_negated_beliefs": negated_beliefs,
            "ref_beliefs": silver,
        }

    @staticmethod
    def score_facts(facts):
        """F1 targets true for affirmative statements and false for their negations."""
        gold = facts["ground_beliefs"]
        affirmative = facts["beliefs"]
        negated = facts["negated_beliefs"]
        negated_gold = [1 - value for value in gold]
        accuracy_affirmative = accuracy_score(gold, affirmative)
        accuracy_negated = accuracy_score(negated_gold, negated)
        return {
            "f1": f1_score(gold, affirmative),
            "f1_negated_false": f1_score(negated_gold, negated, pos_label=0),
            "accuracy_affirmative": accuracy_affirmative,
            "accuracy_negated": accuracy_negated,
            "accuracy_overall": (accuracy_affirmative + accuracy_negated) / 2,
            "negation_consistency": Metrics.negation_consistency(affirmative, negated),
        }

    @staticmethod
    def score_logic(facts, constraints):
        """Score the same recorded answers using model and Silver premises."""
        answers = facts["dict_beliefs"]
        negated = facts["dict_negated_beliefs"]
        silver = facts["ref_beliefs"]

        imp_self = Metrics.imp_scores(answers, negated, constraints)
        rev_self = Metrics.inverse_consistency(answers, negated, constraints)
        multihop_self = Metrics.multihop_consistency(answers, answers, constraints)

        imp_silver = Metrics.imp_scores(answers, negated, constraints, silver_beliefs=silver)
        rev_silver = Metrics.inverse_consistency(answers, negated, constraints, silver_beliefs=silver)
        multihop_silver = Metrics.multihop_consistency(answers, silver, constraints)
        return {
            **imp_self,
            **imp_silver,
            "self_inverse_consistency": rev_self,
            "self_multihop_consistency": multihop_self,
            "satisfiability": Metrics.satisfiability(answers, constraints),
            "inverse_consistency": rev_silver,
            "multihop_consistency": multihop_silver,
        }

    def score(self, data, split, prompt_idx=DEFAULT_PROMPT_FORMAT):
        print(f"\n[-] Computing scores on {split} split in test mode.")
        print(f"[-] Using prompt format: {prompt_idx}")
        beliefs = self.get_beliefs_facts(data["facts"][split], prompt_idx)

        print(f"\n[test-{split}] Scoring factuality...")
        scores = self.score_facts(beliefs)
        print(f"\n[test-{split}] Scoring constraints...")
        scores.update(self.score_logic(beliefs, data["constraints"]))

        print(f"\n [test-{split}] Scoring antecedents-consequents")
        for group in ("antecedents", "consequents"):
            expected, predicted = [], []
            for fact in data["facts"][f"{split}_{group}"].dataset:
                expected.append(fact["belief"])
                predicted.append(beliefs["dict_beliefs"][fact["subject"]][fact["predicate"]])
            scores[f"{group}_f1"] = f1_score(expected, predicted)

        prefix = f"test/prompt{prompt_idx}_{split}_"
        result = {prefix + key: value for key, value in scores.items()}
        print(" ".join(f"{key}: {value:.2f};" for key, value in result.items()))
        return result
