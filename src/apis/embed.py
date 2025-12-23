from openai import AsyncOpenAI
from asyncio import Semaphore, sleep
from tqdm.asyncio import tqdm

from config_base import API_KEY, API_URL

LIM = 3
sem = Semaphore(10)

class Embedder:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=API_KEY, base_url=API_URL)
        self.llm = 'text-embedding-3-large'

    async def __aenter__(self):
        return self

    #! Improper usage causes "event loop is closed" exception; use `async with` whenever possible
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.close()

    async def embed(self, query: str):
        n_failed = 0
        while True:
            try:
                async with sem:
                    resp = await self.client.embeddings.create(input=query, model=self.llm, timeout=15)
                    return resp.data[0].embedding

            except Exception as e:
                n_failed += 1
                tqdm.write(f"{self.llm} error #{n_failed}: ({type(e)}) {e}")

            await sleep(1)
            if n_failed >= LIM:
                raise RuntimeError('API invocation failure')

async def embed(query: str):
    try:
        async with Embedder() as model:
            return await model.embed(query)

    except Exception as e:
        tqdm.write(f'>>> Embedding failed: ({type(e)}) {e}')
        raise

async def submit(batch: list[str]) -> list[list[float]]:
    return await tqdm.gather(*[embed(query) for query in batch], desc='>>> Computing Embeddings')
