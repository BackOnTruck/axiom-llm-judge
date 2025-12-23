import asyncio
from asyncio import Semaphore, sleep
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

from config_base import CHAT_APIs, API_KEY, API_URL
from utils.extract import extract, ExtractionError

LIM = 2 # attempts before failure
DEF_T = 0.3 # default temperature
DEFAULT_MAXLEN = 8192
disable_bar = False
sem = Semaphore(20)

def api_processbar_off():
    global disable_bar
    disable_bar = True

class LLM:
    def __init__(self, llm: str, sys_prompt: str='', lim: int=LIM):
        assert llm in CHAT_APIs, f'{llm} does not support chat completions'

        self.sys_prompt, self.llm, self.lim = sys_prompt, llm, lim
        self.client = AsyncOpenAI(api_key=API_KEY, base_url=API_URL)
        self.reset()

    async def __aenter__(self):
        return self

    #! Improper usage causes "event loop is closed" exception; use `async with` whenever possible
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.close()

    def reset(self):
        self.message = []
        if self.sys_prompt:
            self.add_message('system', self.sys_prompt)

    def add_message(self, role: str, content: str):
        self.message += [{'role': role, 'content': content}]

    def get_task(self, T: float, N: int, maxlen: int):
        return self.client.chat.completions.create(
            model=self.llm,
            messages=self.message,
            temperature=T,
            max_tokens=maxlen,
            n=N,
            timeout=40, # use 120 to generate ground-truth for LiveCodeBench, since LLMs need time for reasoning
        )

    async def generate(self, query: str, T: float, N: int, maxlen: int, do_extract: bool):
        self.add_message('user', query)

        n_failed = 0
        while True:
            try:
                async with sem:
                    # API provider may switch LLM serving platforms; N>1 may fail; we launch N tasks as a workaround
                    #! This will charge us N times for input tokens
                    completions = await asyncio.gather(*[self.get_task(T, 1, maxlen) for _ in range(N)])

                responses = [choice.message.content.strip() for completion in completions for choice in completion.choices] # type: ignore
                if any(len(response) == 0 for response in responses):
                    raise RuntimeError('Empty response')

                if do_extract:
                    responses = [extract(resp) for resp in responses]

                self.add_message('assistant', responses[0])
                return responses
                # msg: history + 1st response, [turns] of dict
                # resp: all N responses, [N] of str

            except ExtractionError:
                raise

            except Exception as e:
                n_failed += 1
                tqdm.write(f"{self.llm} error #{n_failed}: ({type(e)}) {e}")

            await sleep(1)
            if n_failed >= self.lim:
                raise RuntimeError('API invocation failure')

# utils for batches of a single inference pass
async def solve(query: str, T: float, N: int, llm: str, do_extract: bool):
    try:
        async with LLM(llm) as model:
            replies = await model.generate(query, T, N, DEFAULT_MAXLEN, do_extract)
            tqdm.write(f">>> {llm}: {N} response(s), {sum(len(reply) for reply in replies)} characters")

    except ExtractionError as e:
        tqdm.write(f'>>> Extraction error: {e}')
        replies = [f'{type(e)}: {e}' for _ in range(N)]

    except Exception as e:
        replies = [f'' for _ in range(N)]
        tqdm.write(f'>>> {llm} failed: ({type(e)}) {e}')

    return replies


async def submit(batch: list[str], T: float, N: int, llm: str, do_extract: bool=True) -> list[list[str]]:
    tasks = [solve(prompt, T, N, llm, do_extract) for prompt in batch]
    return await (asyncio.gather(*tasks) if disable_bar else tqdm.gather(*tasks, desc='>>> Inference Progress'))

async def gen_code(inst: str, llm: str, N: int, do_extract: bool=True):
    return (await submit([inst], DEF_T, N, llm, do_extract))[0] if N else []
