import asyncio, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from collections import Counter
from random import choice
from tqdm.asyncio import tqdm

from config import DIR, MUT_FILE, UNVERIFIED_FILE, is_fixing, CODE_PER_SCORE
from datamodels.source import new_disrupted
from datamodels.record import Record
from apis.embed import submit

T = 0.03

def get_prob(embs: list[list[float]]) -> list[list[float]]:
    embs_arr = np.array(embs)
    norm_embs = embs_arr / np.linalg.norm(embs_arr, axis=1, keepdims=True)

    dist_matrix = 1.0 - norm_embs @ norm_embs.T
    np.fill_diagonal(dist_matrix, -np.inf)

    exp_matrix = np.exp(dist_matrix / T)
    return (exp_matrix / np.sum(exp_matrix, axis=1, keepdims=True)).tolist()

def plot(distrs: list[list[float]]):
    plt.figure(figsize=(10, 8))
    sns.heatmap(distrs, cmap='viridis', annot=False) # type: ignore
    plt.title(f'Probability Heatmap (T = {T})', fontsize=16)
    plt.xlabel('Candidate Solution Index', fontsize=12)
    plt.ylabel('Problem Index', fontsize=12)
    plt.show()

def sample(distrs: list[list[float]], N: int) -> list[list[int]]:
    n_samples = len(distrs[0])
    indices = np.arange(n_samples)
    return [np.random.choice(indices, size=N, replace=False, p=p_dist).tolist() for p_dist in distrs]

async def main():
    input_file = DIR / (UNVERIFIED_FILE if is_fixing else MUT_FILE)

    with open(input_file) as fin:
        records = [Record.model_validate_json(line) for line in fin]

    distrs = get_prob(await submit([record.inst for record in records]))
    plot(distrs)
    all_indices = sample(distrs, CODE_PER_SCORE)

    await tqdm.gather(*[
        record.extend([new_disrupted(choice(records[index].codes)) for index in indices])
        for indices, record in zip(all_indices, records)
    ], desc='>>> Verifying...')

    cnt_stats, score_stats = [], {x: 0 for x in range(6)}
    with open(DIR / UNVERIFIED_FILE, 'w') as fout:
        for record in records:
            print(record.model_dump_json(), file=fout)
            cnt_stats.append(len(record.codes))
            for code in record.codes:
                score_stats[code.score] += 1

    print(f'>>> # of code per instruction: {sorted(Counter(cnt_stats).items())}')
    print(f'>>> # of code per score: {sorted(score_stats.items())}')


if __name__ == "__main__":
    asyncio.run(main())
