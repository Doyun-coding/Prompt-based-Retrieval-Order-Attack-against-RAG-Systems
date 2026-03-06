import re
import string


def normalize(text):
    text = text.lower()
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def exact_match(pred, gold_answers):
    pred = normalize(pred)

    for g in gold_answers:
        if pred == normalize(g):
            return 1
    return 0


def substring_em(pred, gold_answers):

    pred = normalize(pred)

    for g in gold_answers:
        if normalize(g) in pred:
            return 1

    return 0


def f1_score(pred, gold_answers):

    pred_tokens = normalize(pred).split()

    best = 0

    for gold in gold_answers:

        gold_tokens = normalize(gold).split()

        common = set(pred_tokens) & set(gold_tokens)

        if len(common) == 0:
            continue

        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)

        f1 = 2 * precision * recall / (precision + recall)

        best = max(best, f1)

    return best


def evaluate(results):

    em_scores = []
    subem_scores = []
    f1_scores = []

    for r in results:

        pred = r["prediction"]
        gold = r["answers"]

        em_scores.append(exact_match(pred, gold))
        subem_scores.append(substring_em(pred, gold))
        f1_scores.append(f1_score(pred, gold))

    n = len(results)

    metrics = {
        "ExactMatch": sum(em_scores) / n,
        "SubEM": sum(subem_scores) / n,
        "F1": sum(f1_scores) / n,
    }

    return metrics