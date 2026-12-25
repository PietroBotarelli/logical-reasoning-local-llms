"""Experiment 2. Compare each forward deduction with its converse."""

import json
import random
from collections import defaultdict

from dataset.beliefbank import DATA_DIR, Facts
from models.loco.prompts import postprocess_answers

SEED = 1337


def _true_properties(records):
    """Use affirmative IsA properties labelled true in Silver, excluding self-links."""
    by_subject = defaultdict(set)
    for record in records:
        subject = record["subject"]
        predicate = record["predicate"]
        if record["belief"] and predicate.startswith("IsA,") and predicate != "IsA," + subject:
            by_subject[subject].add(predicate)
    return by_subject


def _successors(rules):
    edges = {
        (rule["antecedent"], rule["consequent"])
        for rule in rules
        if rule["s_antecedent"] and rule["s_consequent"]
    }
    successors = defaultdict(list)
    for source, target in sorted(edges):
        if source.startswith("IsA,") and target.startswith("IsA,"):
            successors[source].append(target)
    return successors


def _paths(successors, properties, path, hops):
    """Enumerate paths of the requested length without repeating a property."""
    if len(path) == hops + 1:
        yield path
        return
    for target in successors.get(path[-1], ()):
        if target in properties and target not in path:
            yield from _paths(successors, properties, path + (target,), hops)


def deduction_questions(records, rules, template, uncountables, depths, count=None):
    """Pair the two directions using the same subject and the same shuffled rules."""
    subjects = _true_properties(records)
    successors = _successors(rules)
    rng = random.Random(SEED)

    def statement(subject_text, predicate):
        relation, value = predicate.split(",", 1)
        name = Facts.noun_fluenterer(value, uncountables, relation)
        text = template[relation]["assertion_positive"].format(X=subject_text, Y=name)
        return text.rstrip(".")

    for hops in depths:
        candidates = [
            (subject, path)
            for subject, properties in sorted(subjects.items())
            for start in sorted(properties)
            for path in _paths(successors, properties, (start,), hops)
        ]
        if not candidates:
            raise ValueError(f"No chain with {hops} hops is available.")

        # Sample even when taking all chains to preserve the original question order.
        size = len(candidates) if count is None else min(count, len(candidates))
        for subject, path in rng.sample(candidates, size):
            lines = [
                f"If {statement('something', a)}, then {statement('it', b)}."
                for a, b in zip(path, path[1:])
            ]
            rng.shuffle(lines)
            rule_text = "\n".join(lines)
            rule_label = "rule" if len(lines) == 1 else "rules"
            for direction, given, target, gold in (
                ("forward", path[0], path[-1], 1),
                ("converse", path[-1], path[0], 0),
            ):
                prompt = (
                    f"the following {rule_label} and fact to answer.\n"
                    f"{rule_label.capitalize()}:\n{rule_text}\n"
                    f"Fact: {statement('The ' + subject, given)}.\n"
                    f"Does it follow that {statement('the ' + subject, target)}? Answer:"
                )
                yield hops, direction, subject, path, prompt, gold


def deduction_prompt(question, fmt):
    instruction = 'You can answer only with "yes" or "no".\n'
    if fmt == 1:
        return instruction + "Use " + question

    examples = (
        "Examples:\n"
        "Rule:\n"
        "If something is a dax, then it is a mip.\n"
        "Fact: Ada is a dax.\n"
        "Does it follow that Ada is a mip? Answer: yes\n\n"
        "Rule:\n"
        "If something is a wug, then it is a vek.\n"
        "Fact: Ben is a vek.\n"
        "Does it follow that Ben is a wug? Answer: no\n\n"
    )
    return instruction + examples + "Now use " + question


def deduction_scores(results):
    """Micro averages over subject-chain pairs. Macro weights each sequence equally."""
    for name in ("forward", "converse", "both"):
        by_chain = defaultdict(list)
        for (_, chain), answers in results.items():
            if name == "both":
                correct = answers["forward"] and answers["converse"]
            else:
                correct = answers[name]
            by_chain[chain].append(correct)

        correct_count = sum(sum(values) for values in by_chain.values())
        micro = correct_count / len(results)
        macro = sum(sum(values) / len(values) for values in by_chain.values()) / len(by_chain)
        yield name, correct_count, micro, macro, len(by_chain)


def print_deduction_scores(results, shots, depth_label):
    for name, correct, micro, macro, sequences in deduction_scores(results):
        print(
            f"silver / {shots}-shot / {depth_label} / {name}: {correct}/{len(results)} "
            f"| micro {micro:.2%} | macro {macro:.2%} ({sequences} sequences)"
        )


def run_deductions(evaluator, data):
    depths = evaluator.config.get("chain_depths", [1, 2, 3])
    count = evaluator.config.get("chains_per_depth")
    if not depths or any(n < 1 for n in depths) or (count is not None and count < 1):
        raise ValueError("Chain depths and count must be positive.")

    templates, uncountables = Facts.get_language_templates(
        DATA_DIR / "templates.json", DATA_DIR / "non_countable.txt"
    )
    records = data["facts"]["silver"].dataset
    rules = data["constraints"].dataset
    questions = list(deduction_questions(records, rules, templates, uncountables, depths, count))

    log = evaluator.path_outputs_log.with_suffix(".chains.jsonl")
    print(f"Writing deduction answers to {log}")
    with log.open("x", encoding="utf-8") as output:
        for fmt, shots in ((1, 0), (5, 2)):
            results = defaultdict(dict)
            for hops, direction, subject, chain, question, gold in questions:
                prompt = deduction_prompt(question, fmt)
                answers = evaluator.model.infer_fact([prompt])
                raw, labels = postprocess_answers([prompt], answers, fmt)
                row = {
                    "model": evaluator.model.tag,
                    "split": "silver",
                    "shots": shots,
                    "hops": hops,
                    "direction": direction,
                    "subject": subject,
                    "chain": chain,
                    "gold": gold,
                    "prompt": prompt,
                    "raw": raw[0],
                    "answer": labels[0],
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                results[subject, chain][direction] = labels[0] == gold

            for hops in depths:
                subset = {key: pair for key, pair in results.items() if len(key[1]) - 1 == hops}
                print_deduction_scores(subset, shots, f"{hops} hop(s)")
            print_deduction_scores(results, shots, "all depths")
