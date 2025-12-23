from Levenshtein import distance
from tqdm import tqdm

from utils.lexer import tokenize
from config import DIR, SAMPLED_FILE, ES_FILE
from metrics.norm import norm
from datamodels.samples import UnverifiedSample

def norm_editdist(src: str, tgt: str, lang: str):
    src_tokens = tokenize(src, lang)
    tgt_tokens = tokenize(tgt, lang)

    return distance(src_tokens, tgt_tokens) / max(len(src_tokens), len(tgt_tokens))

def edit_sim(src: str, tgt: str, lang: str):
    return 1 - norm_editdist(src, tgt, lang)

if __name__ == '__main__':
    with open(DIR / SAMPLED_FILE) as fin:
        samples = [UnverifiedSample.model_validate_json(line) for line in fin]

    for sample in samples:
        if not sample.ref:
            tqdm.write("WARNING: No reference solution found.")

    scores = norm([edit_sim(sample.code, sample.ref, sample.lang) for sample in tqdm(samples, desc='>>> Computing Edit Similarity')])
    with open(DIR / ES_FILE, 'w') as fout:
        for score in scores:
            print(score, file=fout)
