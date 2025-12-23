from pydantic import BaseModel
from tqdm.asyncio import tqdm
from asyncio import Semaphore
from random import choice

from apis.llm import gen_code
from datamodels.rule import Rule
from config import MUT_APIs, TEST_F

sem = Semaphore(8)
class Source(BaseModel):
    code: str
    mutations: list[Rule]
    prev: str | None

    @classmethod
    def new(cls, code: str):
        return cls(code=code, mutations=[], prev=None)

    @property
    def score(self):
        return min([rule.level for rule in self.mutations], default=5)

    async def verify(self, test: str):
        score = self.score

        async with sem:
            behavior = await TEST_F(self.code, test)

        if behavior is None:
            return False # discard code that cannot be compiled or times out
        if 3 <= score <= 5:
            return behavior
        if 0 <= score <= 2:
            return not behavior

        raise ValueError(f'Unexpected score: {score}')

async def mutate(src: Source | None, rule: Rule, inst: str | None=None, llm: str | None=None):
    if not src:
        return None

    if not llm:
        llm = choice(MUT_APIs)

    prompt = rule.render(src.code, inst)
    mutated = (await gen_code(prompt, llm, 1))[0]

    if 'No occurence of ``` in LLM response' in mutated:
        tqdm.write(f'LLM considers mutation infeasible: {rule.desc}')
        return None

    if not mutated:
        return None

    return Source(code=mutated, mutations=src.mutations + [rule], prev=src.code)

# directly discard any failed chain-mutations
async def mutate_chain(src: Source | None, rules: list[Rule], inst: str | None=None, llm: str | None=None):
    orig_code = src.code if src else None
    for rule in rules:
        src = await mutate(src, rule, inst, llm)

    if src:
        src.prev = orig_code

    return src

DISRUPTED = Rule(desc='Disrupt context.', level=0)
def new_disrupted(code: Source):
    return Source(code=code.code, mutations=[DISRUPTED], prev=None)
