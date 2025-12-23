from asyncio.subprocess import create_subprocess_exec as run, PIPE
from asyncio import wait_for, Semaphore
from tempfile import TemporaryDirectory as TempDir
from pathlib import Path
from tqdm.asyncio import tqdm
import os

from datamodels.record import Record
from config_base import deepseek
from datamodels.source import Source
from apis.llm import gen_code, api_processbar_off
from utils.log import log
from datamodels.samples_verified import Sample

api_processbar_off()

template = '''\
You are an expert software architect with a focus on writing clean, high-quality code. Your task is to review the provided source code for code smells and architectural anti-patterns.

### Notes
1. Your analysis must ignore the code's behavior. Do NOT report on:
- Functional bugs or correctness.
- Security vulnerabilities.
- Performance characteristics.
- Other behavioral aspects.

2. Focus exclusively on localized or structural quality issues that impact the code's long-term health. Examples include, but are not limited to:
- Magic Numbers: Unexplained numeric literals.
- Duplicated Code: Identical or very similar code blocks in multiple places.
- Long Methods/Functions: Subroutines that are too long and likely do more than one thing.
- Poor Naming: Vague or misleading names for variables, functions, or classes.
- Dead Code: Variables, functions, or imports that are declared but never used.
- Tight Coupling: Classes or modules that are overly dependent on each other.
- Inconsistent Formatting: Violations of standard style conventions for the language.

### Program to analyze
{code}

### Instructions
For each issue you identify, provide a report entry with the following fields:
- A concise name for the code smell (e.g., 'Magic Number', 'Duplicated Code', etc.).
- Its description.

Report in human-readable format, instead of formats like JSON.
If you find no potential issues, you must respond that no potential code quality issues were identified.'''

cmds = {
    'cpp': "cppcheck main.cpp --enable=all --quiet",
    'java': 'pmd check -d main.java -f text -R "category/java/bestpractices.xml,category/java/codestyle.xml,category/java/design.xml"',
    'python': 'pylint main.py'
}

filenames = {
    'cpp': 'main.cpp',
    'python': 'main.py',
    'java': 'main.java'
}

sem = Semaphore(10)

def check(code: int, lang: str):
    if lang == 'python':
        return not (code & 32)
    if lang == 'java':
        return code in {0, 4, 5}
    if lang == 'cpp':
        return not code

    raise ValueError(f'Unexpected language: {lang}')

class UnverifiedSample(Sample):
    prev: str | None # for diff comparison
    ref: str # placeholder
    mutations: str
    llm_diag: str | None # LLM analysis of code quality
    tool_diag: str | None # static analysis of code quality

    @classmethod
    def new(cls, record: Record, src: Source, ref: str):
        return cls(
            inst=record.inst,
            code=src.code,
            lang=record.lang,
            score=src.score,
            prev=src.prev,
            ref=ref,
            mutations='\n'.join(f'({mut.level}): {mut.desc}' for mut in src.mutations),
            llm_diag=None,
            tool_diag=None
        )

    async def diagnosis(self):
        if self.llm_diag is None:
            diag = (await gen_code(template.format(code=self.code), deepseek, 1, False))[0]
            self.llm_diag = diag or None

        if self.tool_diag is None:
            with TempDir(dir='./tmp') as temp_dir:
                work_dir = os.path.abspath(temp_dir)
                cmd = ['bash', '-c', f'cd {work_dir} && {cmds[self.lang]}']
                filename = filenames[self.lang]

                (Path(work_dir) / filename).write_text(self.code)
                proc = await run(*cmd, stdout=PIPE, stderr=PIPE)

                try:
                    stdout, stderr = map(lambda x: x.decode(), await wait_for(proc.communicate(), timeout=60))
                    assert proc.returncode is not None, 'Fatal error: return code not found'

                    if not check(proc.returncode, self.lang):
                        tqdm.write(f'!!! {self.lang}: Unexpected error code: {proc.returncode}')
                        return await log([
                            ('lang', self.lang),
                            ('exit-code', str(proc.returncode)),
                            ('stdout', stdout),
                            ('stderr', stderr),
                        ], 'linting', False)

                except Exception as e:
                    tqdm.write(f'Unexpected error during linting: ({type(e)}) {e}')
                    return await log([
                        ('lang', self.lang),
                        ('exception', f'({type(e)}) {e}'),
                    ], 'linter crashing', False)

                self.tool_diag = f'--- stdout ---\n{stdout}\n\n--- stderr ---\n{stderr}'
