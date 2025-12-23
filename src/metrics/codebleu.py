'Only compatible with older tree-sitter versions. Use `pip install tree-sitter-<lang>==0.21`.'
from codebleu import calc_codebleu
from functools import partial
from tqdm import tqdm

from utils.lexer import tokenize
from config import DIR, SAMPLED_FILE, CBLEU_FILE
from metrics.norm import norm
from datamodels.samples import UnverifiedSample

def codebleu(pred: str, ref: str, lang: str):
    tok = partial(tokenize, lang=lang)
    return calc_codebleu([ref], [pred], lang, tokenizer=tok)['codebleu'] * 100

if __name__ == '__main__':
    with open(DIR / SAMPLED_FILE) as fin:
        samples = [UnverifiedSample.model_validate_json(line) for line in fin]

    for sample in samples:
        if not sample.ref:
            tqdm.write("WARNING: No reference solution found.")

    scores = norm([codebleu(sample.code, sample.ref, sample.lang) for sample in tqdm(samples, desc='>>> Computing CodeBLEU')])
    with open(DIR / CBLEU_FILE, 'w') as fout:
        for score in scores:
            print(score, file=fout)
