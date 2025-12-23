from pathlib import Path

CLOSED_LLMs = [
    # gpt := 'gpt-5', # Minimal reasoning
    # claude := 'claude-sonnet-4-20250514',
    gemini := 'gemini-2.5-flash-nothinking',
]

OPEN_LLMs = [
    deepseek := 'deepseek-v3.1-250821',
    qwen := 'qwen3-coder-480b-a35b-instruct',
    kimi := 'kimi-k2-0711-preview',
]
CHAT_APIs = CLOSED_LLMs + OPEN_LLMs
MUT_APIs = CHAT_APIs # LLMs for mutation

API_KEY = 'sk-***'
API_URL = 'https://******'

ORIG_FILE = '1-orig.jsonl'
GT_FILE = 'ground-truth.jsonl'
MUT_FILE = 'mutated.jsonl'
UNVERIFIED_FILE = 'unverified.jsonl'
SAMPLED_FILE = 'sampled.jsonl'
VERIFIED_FILE = 'verified.jsonl'

HUMAN_FILE = 'human.jsonl'
CHRF_FILE = 'chrfpp.jsonl'
CBLEU_FILE = 'codebleu.jsonl'
ES_FILE = 'edit_sim.jsonl'

IS_FILE = 'ice_score.jsonl'
CJ_FILE = 'codejudge.jsonl'
CV_FILE = 'codevisionary.jsonl'

ISG_FILE = 'ice_score-gemini.jsonl'
CJG_FILE = 'codejudge-gemini.jsonl'
CVG_FILE = 'codevisionary-gemini.jsonl'

SCORE_FILES = {
    'Ground-Truth': HUMAN_FILE,
    'ChrF++': CHRF_FILE,
    'CodeBLEU': CBLEU_FILE,
    'Edit Similarity': ES_FILE,
    'ICE-Score-DeepSeek': IS_FILE,
    'CodeJudge-DeepSeek': CJ_FILE,
    'CodeVisionary-DeepSeek': CV_FILE,
    'ICE-Score-Gemini': ISG_FILE,
    'CodeJudge-Gemini': CJG_FILE,
    'CodeVisionary-Gemini': CVG_FILE,
}

SETS = {
    bcb := 'bcb',
    aider := 'aider',
    apps := 'apps',
    lcb := 'lcb',
}

MUT_RULEs = Path('mutation_rules.json')

DIRs = {
    bcb: Path('data/bcb_hard'),
    aider: Path('data/aider_plg'),
    apps: Path('data/apps'),
    lcb: Path('data/lcb_hard'),
}
