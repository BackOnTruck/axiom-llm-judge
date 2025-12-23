from pydantic import BaseModel
import json

from config_base import MUT_RULEs


template = '''\
You are to mutate a code snippet with a given rule.

### Mutation Rule
{rule}

### Code to Mutate
{code}

Please mutate the code, strictly following these steps:
1. Analyze the code to make sure you understand it.
2. Determine whether the mutation is feasible. If not, declare it's infeasible and terminate the procedure; otherwise continue.
3. Plan specific code changes to make.
4. Output the mutated code in a markdown code block. The code must not include any comments or docstrings, but non-functional language features like Python type anntations are allowed.

Note that your output must contain exactly 1 markdown code block if mutation is feasible, or no code block if infeasible.
Otherwise we may fail to extract your results.
'''

class Rule(BaseModel):
    desc: str
    from_scratch: bool=False
    level: int

    def render(self, src: str | None, inst: str | None=None):
        if self.from_scratch:
            assert inst, 'Instructions unavailable'
            return inst

        assert src, 'Code unavailable'
        return template.format(rule=self.desc, code=src)

def load_rules():
    rules: list[Rule] = [Rule.model_validate(item) for item in json.loads(MUT_RULEs.read_text())]
    grouped_rules = {level: [rule for rule in rules if rule.level == level] for level in range(1, 6)}

    print(f'Rule stats:')
    for level in range(1, 6):
        print(f'- type {level}: {len(grouped_rules[level])} rules')

    return grouped_rules
