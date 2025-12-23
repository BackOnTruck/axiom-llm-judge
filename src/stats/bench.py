from typing import Iterable
import lizard
from tqdm import tqdm

from config_base import DIRs, UNVERIFIED_FILE, VERIFIED_FILE, SAMPLED_FILE
from datamodels.samples import UnverifiedSample
from datamodels.samples_verified import Sample
from datamodels.record import Record

def avg(s: Iterable[float]):
    x = list(s)
    return sum(x) / len(x)

def stats(samples: Iterable[Sample], title: str):
    scores = {x: 0 for x in range(-1, 6)}
    loc, cc, toks, reqs, langs = [], [], [], set(), {'cpp': 0, 'java': 0, 'python': 0}

    for sample in tqdm(samples, desc=f'>>> Processing {title}'):
        ext = {'python': 'py', 'java': 'java', 'cpp': 'cpp'}[sample.lang]

        reqs.add(sample.inst)
        scores[sample.score] += 1
        analysis = lizard.analyze_file.analyze_source_code(f'main.{ext}', sample.code)
        funcs = analysis.function_list

        loc.append(analysis.nloc)
        cc.append(max(func.cyclomatic_complexity for func in funcs) if funcs else 1.0)
        toks.append(analysis.token_count)
        langs[sample.lang] += 1

    del scores[-1]
    tqdm.write(f'{title} & {" & ".join(str(scores[x]) for x in range(6))} & {avg(loc):.1f} & {avg(cc):.1f} & {avg(toks):.0f} & {len(reqs)} & {sum(scores.values())}')
    tqdm.write(str(langs))

unv_samples: list[UnverifiedSample] = []
samp_samples: list[UnverifiedSample] = []
samples: list[Sample] = []

for DIR in DIRs.values():
    with open(DIR / UNVERIFIED_FILE) as fin:
        for line in tqdm(fin, desc='>>> Loading records...'):
            record = Record.model_validate_json(line)
            unv_samples.extend([UnverifiedSample.new(record, code, '') for code in record.codes])

    with open(DIR / SAMPLED_FILE) as fin:
        samp_samples.extend([UnverifiedSample.model_validate_json(line) for line in fin])

    with open(DIR / VERIFIED_FILE) as fin:
        samples.extend([Sample.model_validate_json(line) for line in fin])

stats(unv_samples, 'Unv.')
stats(samp_samples, 'Samp.')
stats(samples, 'V.')

total = n_total = 0
for s1, s2 in zip(samp_samples, samples, strict=True):
    x1, x2 = s1.score, s2.score
    if -1 not in (x1, x2):
        total += 1
        if x1 != x2:
            n_total += 1

print(f'{n_total} / {total} = {n_total / total:.2%}')
