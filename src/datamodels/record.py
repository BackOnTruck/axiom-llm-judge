from pydantic import BaseModel
import json, asyncio
from random import choice

from datamodels.source import Source, mutate_chain, mutate
from datamodels.rule import Rule

class Record(BaseModel):
    lang: str
    inst: str
    codes: list[Source]
    test: str

    @classmethod
    def from_json(cls, s: str):
        js: dict = json.loads(s)
        codes = [Source.new(js['gold'])] if js.get('gold', '') else []
        codes.extend([Source.new(code) for code in js.get('alt_gold', [])])

        return cls(
            lang=js['lang'],
            inst=js['input'],
            codes=codes,
            test=js['test']
        )

    async def validate_gold(self):
        n_gold = len(self.codes)
        assert n_gold, f'At least 1 ground-truth code expected; found none'
        assert all(code.score == 5 for code in self.codes), f'Non-ground truth code found'

        flags = await asyncio.gather(*[code.verify(self.test) for code in self.codes])
        self.codes = [code for code, flag in zip(self.codes, flags) if flag]
        return self.codes != []

    async def extend(self, sources: list[Source | None]):
        srcs = [s for s in sources if s]
        flags = await asyncio.gather(*[src.verify(self.test) for src in srcs])
        self.codes.extend([src for src, flag in zip(srcs, flags) if flag])

    async def mutate_multi(self, rules: list[Rule], llm: str | None = None):
        golds = list(filter(lambda x: x.score == 5, self.codes))
        assert golds, 'No ground-truth code available'

        new_srcs = await asyncio.gather(*[
            mutate(choice(golds), rule, self.inst, llm)
            for rule in rules
        ])
        await self.extend(new_srcs)

    async def mutate_chains(self, rule_chains: list[list[Rule]]):
        golds = list(filter(lambda x: x.score == 5, self.codes))
        assert golds, 'No ground-truth code available'

        new_srcs = await asyncio.gather(*[
            mutate_chain(choice(golds), chain)
            for chain in rule_chains
        ])
        await self.extend(new_srcs)
