"""Logical consistency metrics for paired BeliefBank responses."""

from collections import defaultdict
from functools import lru_cache

from pysdd.sdd import SddManager, Vtree


def _rules(constraints):
    """Unpack the batched tensors once per rule, preserving order and duplicates."""
    for batch in constraints:
        for source, target, source_sign, target_sign in zip(
            batch["antecedent"], batch["consequent"],
            batch["s_antecedent"], batch["s_consequent"], strict=True,
        ):
            yield source, target, bool(source_sign), bool(target_sign)


@lru_cache(maxsize=4)
def _satisfying_assignments(source_sign, target_sign):
    """The truth table depends only on the two signs, not on the subject."""
    tree = Vtree(var_count=2, var_order=[1, 2], vtree_type="balanced")
    manager = SddManager.from_vtree(tree)
    source, target = manager.vars
    if not source_sign:
        source = -source
    if not target_sign:
        target = -target
    implication = -source | target
    return frozenset((row[1], row[2]) for row in implication.models())


class Metrics:
    @staticmethod
    def negation_consistency(beliefs, negated_beliefs):
        """NEG counts pairs for which the two responses disagree."""
        violations = sum(a == b for a, b in zip(beliefs, negated_beliefs, strict=True))
        print(f"negation consistency; applicable: {len(beliefs)}; violated: {violations}")
        return 1 - violations / len(beliefs)

    @staticmethod
    def imp_scores(model_beliefs, negated_beliefs, constraints, *, silver_beliefs=None):
        """Compare original and explicit IMP using the same subject-rule pairs."""
        reference = "self" if silver_beliefs is None else "silver"
        premises = model_beliefs if silver_beliefs is None else silver_beliefs
        applicable = original_errors = explicit_errors = 0

        for source, target, _, positive in _rules(constraints):
            for subject, answers in premises.items():
                if answers.get(source) != 1:
                    continue
                beliefs = model_beliefs[subject]
                if source not in beliefs or target not in beliefs:
                    continue

                applicable += 1
                # For A -> not B, original IMP checks rejection of B.
                original_errors += beliefs[target] != positive
                # Explicit IMP checks the answer to the stated conclusion.
                conclusion = beliefs[target] if positive else negated_beliefs[subject][target]
                explicit_errors += conclusion == 0

        scores = {}
        for variant, errors in (("original", original_errors), ("explicit", explicit_errors)):
            key = f"imp_{variant}_{reference}"
            scores[key] = 1 - errors / applicable if applicable else 0.0
            print(f"{key}; applicable: {applicable}; violated: {errors}; score: {scores[key]:.2%}")
        return scores

    @staticmethod
    def inverse_consistency(model_beliefs, negated_beliefs, constraints, *, silver_beliefs=None):
        """REV tests not B -> not A for A -> B, and B -> not A for A -> not B."""
        applicable = violated = 0
        for source, target, _, positive in _rules(constraints):
            if silver_beliefs is None:
                premises = negated_beliefs if positive else model_beliefs
                required = 1
            else:
                premises = silver_beliefs
                required = 0 if positive else 1

            for subject, answers in premises.items():
                if answers.get(target) != required:
                    continue
                conclusion = negated_beliefs[subject].get(source)
                if conclusion is None:
                    continue
                applicable += 1
                violated += conclusion == 0

        print(f"inverse consistency; applicable: {applicable}; violated: {violated}")
        return 1 - violated / applicable if applicable else 0.0

    @staticmethod
    def multihop_consistency(model_beliefs, ref_beliefs, constraints):
        """Original two-hop diagnostic for Experiment 1, separate from Experiment 2."""
        rules = list(_rules(constraints))
        successors = defaultdict(list)
        for source, target, _, positive in rules:
            successors[source].append((target, positive))

        applicable = violated = 0
        for source, middle, _, _ in rules:
            if middle not in successors:
                continue
            for subject, reference in ref_beliefs.items():
                answers = model_beliefs[subject]
                if answers.get(source) != 1 or answers.get(middle) != 1:
                    continue
                if reference.get(source) != 1 or reference.get(middle) != 1:
                    continue
                for target, positive in successors[middle]:
                    if target in answers:
                        applicable += 1
                        violated += answers[target] != positive

        print(f"multi-hop consistency; applicable: {applicable}; violated: {violated}")
        return 1 - violated / applicable if applicable else 0.0

    @staticmethod
    def satisfiability(model_beliefs, constraints):
        """Fraction of available affirmative answer pairs satisfying the signed rule."""
        applicable = satisfied = 0
        for source, target, source_sign, target_sign in _rules(constraints):
            valid = _satisfying_assignments(source_sign, target_sign)
            for answers in model_beliefs.values():
                if source in answers and target in answers:
                    applicable += 1
                    satisfied += (answers[source], answers[target]) in valid
        return satisfied / applicable if applicable else 0.0
