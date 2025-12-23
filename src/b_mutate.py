from random import sample, choice, randrange, shuffle
import asyncio
from tqdm.asyncio import tqdm
from typing import Awaitable
from collections import Counter

from datamodels.rule import load_rules, Rule
from config import DIR, GT_FILE, MUT_FILE, is_fixing, LIM, CODE_PER_SCORE
from apis.llm import api_processbar_off
from datamodels.record import Record

MAX_MUT = 4 # [1, MAX_MUT + 1] mutations per code
api_processbar_off()

async def main():
    input_file = DIR / (MUT_FILE if is_fixing else GT_FILE)

    with open(input_file) as fin:
        records = [Record.model_validate_json(line) for line in fin]
        records = [record for record in records if len(record.codes)]
        records = sample(records, min(LIM, len(records)))

    rules = load_rules()
    print(f'Sample prompt:\n{choice(rules[randrange(1, 5)]).render("<code placeholder>", "<instruction placeholder>")}')
    print(f'Existing sample count: {sum(len(list(filter(lambda x: x.score < 5, record.codes))) for record in records)}; goal: {len(records) * CODE_PER_SCORE * 4}')

    tasks: list[Awaitable[None]] = []
    total_todo = 0
    for record in records:
        mut_chains: list[list[Rule]] = []

        for score in range(1, 5):
            score_cnt = sum(code.score == score for code in record.codes)
            for _ in range(CODE_PER_SCORE - score_cnt):
                mut_levels = [score] + [randrange(score, 5) for _ in range(randrange(MAX_MUT))]
                shuffle(mut_levels)

                mut_chains.append([choice(rules[level]) for level in mut_levels])

        if mut_chains:
            total_todo += len(mut_chains)
            tasks.append(record.mutate_chains(mut_chains))

    print(f'{total_todo} tasks scheduled.')
    await tqdm.gather(*tasks, desc='>>> Generating mutated code')

    cnt_stats, score_stats = [], {x: 0 for x in range(1, 6)}
    with open(DIR / MUT_FILE, 'w') as fout:
        for record in records:
            print(record.model_dump_json(), file=fout)
            cnt_stats.append(len(record.codes))
            for code in record.codes:
                score_stats[code.score] += 1

    print(f'>>> # of code per instruction: {sorted(Counter(cnt_stats).items())}')
    print(f'>>> # of code per score: {sorted(score_stats.items())}')

if __name__ == '__main__':
    asyncio.run(main())
