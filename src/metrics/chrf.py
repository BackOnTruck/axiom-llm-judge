from collections import Counter
from typing import Iterable
from tqdm import tqdm

from utils.lexer import tokenize
from config import DIR, CHRF_FILE, SAMPLED_FILE
from datamodels.samples import UnverifiedSample
from metrics.norm import norm

def get_ngrams(sequence: Iterable[str], n: int):
    # character-ngrams: str -> tuple of str (characters); token-ngrams: list[str] -> tuple of str (tokens)
    seq = tuple(sequence)
    return Counter(seq[i : i + n] for i in range(len(seq) - n + 1))

def update_stats(pred_ngrams: Counter[tuple[str, ...]], ref_ngrams: Counter[tuple[str, ...]], precisions: list[float], recalls: list[float]):
    match = sum((pred_ngrams & ref_ngrams).values())
    pred = sum(pred_ngrams.values())
    ref = sum(ref_ngrams.values())

    prec, rec = (match / pred, match / ref) if match else (0, 0)
    precisions.append(prec)
    recalls.append(rec)

def chrfpp(prediction: str, reference: str, lang: str):
    'Computes ChrF++ between `prediction` and `reference` under programming language `lang`; returns a percentage score'
    char_order = 6
    token_order = 2
    beta = 2.0

    # for token-ngrams: tokenize (ignoring whitespace tokens)
    pred_toks = tokenize(prediction, lang)
    ref_toks = tokenize(reference, lang)
    if not pred_toks or not ref_toks:
        return 0.0

    # for character-ngrams: remove whitespace characters
    pred_chars = ''.join(prediction.split())
    ref_chars = ''.join(reference.split())

    precisions: list[float] = []
    recalls: list[float] = []

    # character: 1-gram to 6-gram
    for n in range(1, char_order + 1):
        pred_char_ngrams = get_ngrams(pred_chars, n)
        ref_char_ngrams = get_ngrams(ref_chars, n)
        update_stats(pred_char_ngrams, ref_char_ngrams, precisions, recalls)

    # token: 1-gram to 2-gram
    for n in range(1, token_order + 1):
        pred_token_ngrams = get_ngrams(pred_toks, n)
        ref_token_ngrams = get_ngrams(ref_toks, n)
        update_stats(pred_token_ngrams, ref_token_ngrams, precisions, recalls)

    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    return (1 + beta ** 2) / (1 / p + beta ** 2 / r) * 100

if __name__ == '__main__':
    with open(DIR / SAMPLED_FILE) as fin:
        samples = [UnverifiedSample.model_validate_json(line) for line in fin]

    for sample in samples:
        if not sample.ref:
            tqdm.write("WARNING: No reference solution found.")

    scores = norm([chrfpp(sample.code, sample.ref, sample.lang) for sample in tqdm(samples, desc='>>> Computing ChrF++')])
    with open(DIR / CHRF_FILE, 'w') as fout:
        for score in scores:
            print(score, file=fout)
