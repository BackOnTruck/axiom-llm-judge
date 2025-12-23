import asyncio
from random import sample, choice
from tqdm.asyncio import tqdm
from collections import Counter

from config import DIR, ORIG_FILE, PRELIM_LIM, GT_FILE, is_fixing, CODE_PER_SCORE
from apis.llm import api_processbar_off
from datamodels.record import Record
from datamodels.rule import load_rules

api_processbar_off()

async def main():
    input_file = DIR / (GT_FILE if is_fixing else ORIG_FILE)

    with open(input_file) as fin:
        # Load instructions
        records = [Record.model_validate_json(line) if is_fixing else Record.from_json(line) for line in fin]
        # Verify that the ground-truth solution can pass all test under the current environment
        flags: list[bool] = await tqdm.gather(*[record.validate_gold() for record in records], desc='>>> Validating existing ground-truths')
        tqdm.write(f'Ground-truth solutions: {sum(flags)} Passed; {len(flags) - sum(flags)} Failed')
        records = [record for (record, flag) in zip(records, flags) if flag]
        # Keep at most PRELIM_LIM instructions
        records = sample(records, min(PRELIM_LIM, len(records)))

    rules = load_rules()[5]
    print(f'Sample prompt:\n{choice(rules).render("<code placeholder>", "<instruction placeholder>")}')
    tasks = [
        record.mutate_multi([choice(rules) for _ in range(CODE_PER_SCORE - len(record.codes))])
        for record in records
        if len(record.codes) < CODE_PER_SCORE
    ]

    await tqdm.gather(*tasks, desc='>>> Generating alterative ground-truths')

    stats = []
    with open(DIR / GT_FILE, 'w') as fout:
        for record in records:
            print(record.model_dump_json(), file=fout)
            stats.append(len(record.codes))

    print(f'>>> # of ground-truths per instruction: {sorted(Counter(stats).items())}')

if __name__ == '__main__':
    asyncio.run(main())
