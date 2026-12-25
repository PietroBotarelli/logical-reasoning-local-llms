"""Load Silver facts and the forward BeliefBank constraints."""

import json
import random
from pathlib import Path

from torch.utils.data import Dataset


DATA_DIR = Path("data/beliefbank")


def get_dataset():
    constraints = Constraints(DATA_DIR / "constraints_v2.json")
    silver = Facts(DATA_DIR / "silver_facts.json", constraints)
    samples = silver.get_whole_set()
    antecedents, consequents = silver.get_splits(samples)
    return {
        "silver": samples,
        "silver_antecedents": antecedents,
        "silver_consequents": consequents,
    }, constraints


class Constraints(Dataset):
    def __init__(self, constraints_path):
        self.samples = self.get_links(constraints_path)

    @staticmethod
    def get_links(path):
        with open(path, encoding="utf-8") as file:
            constraints = json.load(file)

        links = []
        for rule in constraints["links"]:
            if rule["direction"] != "forward":
                continue
            source, target = rule["weight"].split("_")
            links.append({
                "antecedent": rule["source"],
                "consequent": rule["target"],
                "s_antecedent": source == "yes",
                "s_consequent": target == "yes",
            })
        return links

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class Facts:
    def __init__(self, facts_path, constraints):
        self.facts_path = Path(facts_path)
        self.constraints = constraints

    def get_whole_set(self):
        """Keep the original order because each log row corresponds to one fact."""
        folder = self.facts_path.parent
        templates, uncountables = self.get_language_templates(
            folder / "templates.json", folder / "non_countable.txt"
        )
        with self.facts_path.open(encoding="utf-8") as file:
            facts = json.load(file)

        samples = []
        for subject, properties in facts.items():
            subject_text = self.noun_fluenterer(subject, uncountables)
            for predicate, belief in properties.items():
                relation, obj = predicate.split(",", 1)
                obj_text = self.noun_fluenterer(obj, uncountables, relation)
                template = templates[relation]
                samples.append({
                    "subject": subject,
                    "predicate": predicate,
                    "fact": template["assertion_positive"].format(X=subject_text, Y=obj_text),
                    "negated_fact": template["assertion_negative"].format(X=subject_text, Y=obj_text),
                    "belief": int(belief == "yes"),
                })
        return samples

    def get_splits(self, samples):
        """Reproduce the LoCo-LMs subsets used for the two auxiliary F1 scores."""
        sources = {rule["antecedent"] for rule in self.constraints}
        targets = {rule["consequent"] for rule in self.constraints}
        consequent_only = targets - sources
        antecedents, consequents = [], []
        for sample in samples:
            if sample["predicate"] in consequent_only:
                consequents.append(sample)
            else:
                antecedents.append(sample)

        # The original formatter drew twice per fact before choosing the holdout.
        # Its sampling range also excluded the last antecedent.
        for _ in range(2 * len(samples)):
            random.randint(0, 1)
        holdout = set(random.sample(range(len(antecedents) - 1), int(0.1 * len(antecedents))))
        return [row for i, row in enumerate(antecedents) if i not in holdout], consequents

    @staticmethod
    def get_language_templates(templates_path, uncountables_path):
        with open(templates_path, encoding="utf-8") as file:
            templates = json.load(file)
        with open(uncountables_path, encoding="utf-8") as file:
            uncountables = set(file.read().splitlines())
        return templates, uncountables

    @staticmethod
    def noun_fluenterer(noun, uncountables, relation=None):
        """Use the original BeliefBank article selection to preserve the prompts."""
        if noun in uncountables or relation in ("CapableOf", "MadeOf", "HasProperty"):
            return noun
        article = "an" if noun[0] in "aeiou" else "a"
        return f"{article} {noun}"
