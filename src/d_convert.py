import asyncio
from tqdm.asyncio import tqdm
from itertools import product
from joblib import Parallel, delayed
from random import randrange

from datamodels.record import Record
from datamodels.samples import UnverifiedSample
from config import SAMPLED_FILE, DIR, UNVERIFIED_FILE, is_fixing, SAMPLE_PER_SCORE
from metrics.edit import norm_editdist
from utils.lexer import filter_code


def select(seq: list[UnverifiedSample], k: int, lang: str):
    'Select `k` representative samples from `seq` based on edit distance'
    N = len(seq)
    if k >= N:
        return seq

    tasks = product(range(N), repeat=2)
    flat_dist: list[float] = Parallel(50)(delayed(norm_editdist)(seq[i].code, seq[j].code, lang) for i, j in tasks) # type: ignore
    dist = [flat_dist[i * N : (i + 1) * N] for i in range(N)]

    init = randrange(N)
    reps = [init]
    min_dists = [dist[i][init] for i in range(N)]

    while len(reps) < k:
        max_dist = max_pos = -1

        for i in range(N):
            if i not in reps and max_dist < min_dists[i]:
                max_dist = min_dists[i]
                max_pos = i

        reps.append(max_pos)
        for i in range(N):
            min_dists[i] = min(min_dists[i], dist[i][max_pos])

    return [seq[x] for x in reps]

async def main():
    if is_fixing:
        with open(DIR / SAMPLED_FILE) as fin:
            samples = [UnverifiedSample.model_validate_json(line) for line in fin]

    else:
        with open(DIR / UNVERIFIED_FILE) as fin:
            records = [Record.model_validate_json(line) for line in fin]

        # expand each record into a list of samples
        samples: list[UnverifiedSample] = []
        for index, record in tqdm(enumerate(records, start=1), desc='>>> Removing comments'):
            cands = [code for code in record.codes if code.score == 5]
            if not cands:
                tqdm.write(f'WARNING: no 5-point programs found')
                ref = 'N/A'
            elif new_cands := [code for code in cands if code.prev is None]:
                ref = new_cands[0].code
            else:
                tqdm.write(f'WARNING: no native reference found; falling back to augmented references')
                ref = cands[0].code

            for code in record.codes:
                code.code = filter_code(code.code, record.lang) # turns overly short code into blank strings
                if code.code:
                    samples.append(UnverifiedSample.new(record, code, ref))

        # select sample for each target score
        samples_scores_langs: dict[tuple[int, str], list[UnverifiedSample]] = {
            (x, y): []
            for x in range(6)
            for y in ('python', 'cpp', 'java')
        }
        for sample in samples:
            samples_scores_langs[(sample.score, sample.lang)].append(sample)

        samples = [sample
            for (_, lang), candidates in tqdm(samples_scores_langs.items(), desc='>>> Processing each language & score')
            for sample in select(candidates, SAMPLE_PER_SCORE, lang)
        ]

    # LLM & linter diagnosis
    await tqdm.gather(*[sample.diagnosis() for sample in samples], desc='>>> Generating diagnosis reports')

    score_stats = {x: 0 for x in range(6)}
    lang_stats = {'python': 0, 'cpp': 0, 'java': 0}
    with open(DIR / SAMPLED_FILE, 'w') as fout:
        for index, sample in enumerate(samples):
            print(sample.model_dump_json(), file=fout)
            score_stats[sample.score] += 1
            lang_stats[sample.lang] += 1

            if not sample.llm_diag or not sample.tool_diag:
                print(f'>>> Warning: diagnosis incomplete for sample #{index}')

    print(f'>>> # of code per score: {sorted(score_stats.items())}')
    print(f'>>> # of code per language: {lang_stats}')
    print(f'Total {sum(score_stats.values())} samples.')

if __name__ == "__main__":
    asyncio.run(main())
