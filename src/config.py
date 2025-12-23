from argparse import ArgumentParser
from typing import Callable, Awaitable

from test import test_bcb, test_aider, test_apps, test_lcb
from config_base import *

parser = ArgumentParser()
parser.add_argument('-s', '--set', choices=SETS, required=True)
parser.add_argument('-f', '--fix', action='store_true')
args = parser.parse_args()

dataset, is_fixing = args.set, args.fix

DIR = DIRs[dataset]

TEST_F: Callable[[str, str], Awaitable[bool | None]] = {
    bcb: test_bcb,
    aider: test_aider,
    apps: test_apps,
    lcb: test_lcb,
}[dataset]

PRELIM_LIM = 150 # instructions per dataset, during ground-truth augmentation stage
LIM = 100 # instructions per dataset
CODE_PER_SCORE = 3
SAMPLE_PER_SCORE = 30 if dataset == aider else 80 # aider is the only multilingual dataset
