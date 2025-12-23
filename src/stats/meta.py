from krippendorff import alpha
from scipy.stats import kendalltau, spearmanr
import numpy as np

from config_base import DIRs, SCORE_FILES, VERIFIED_FILE
from datamodels.samples_verified import Sample

def evaluate(predictions: list[int], references: list[int], title: str, langs: list[str]): #! WIP
    ans = ''
    all_pred: list[int] = []

    for lang in 'python', 'cpp', 'java':
        if lang not in langs:
            continue

        pred, ref = zip(*[(p, r) for p, r, l in zip(predictions, references, langs) if p != -1 != r and l == lang])
        all_pred.extend(pred)

        rho = spearmanr(pred, ref).statistic # type: ignore
        tau = kendalltau(pred, ref).statistic # type: ignore
        a = alpha([pred, ref], level_of_measurement='ordinal')

        ans += f'& {rho * 100:.1f} & {tau * 100:.1f} & {a * 100:.1f} '

    print(f'{title} & {np.mean(all_pred):.2f} ± {np.std(all_pred):.2f} {ans}')

if __name__ == '__main__':
    # per-dataset evaluation
    langs: list[str] = []
    all_ref_scores: list[int] = []
    all_metric_scores: dict[str, list[int]] = {s: [] for s in SCORE_FILES}

    for dataset, DIR in DIRs.items():
        with open(DIR / VERIFIED_FILE) as fin:
            samples = [Sample.model_validate_json(line) for line in fin]
            ref_scores = [sample.score for sample in samples]
            all_ref_scores.extend(ref_scores)
            langs.extend(sample.lang for sample in samples)

            if any(score < 0 or score > 5 for score in ref_scores):
                print(f"Warning: invalid score(s) in dataset '{dataset}'")

        for metric, file in SCORE_FILES.items():
            with open(DIR / file) as fin:
                scores = [int(line) for line in fin]
                all_metric_scores[metric].extend(scores)

    print(f'------ overall ------')
    for metric, all_scores in all_metric_scores.items():
        evaluate(all_scores, all_ref_scores, metric, langs)
