import asyncio, json
from pathlib import Path

from utils.zip import decompress_apps, unzip_lcb
from utils.test import run_script

async def test_bcb(code: str, test: str):
    return await run_script(f'{code}\n\n{test}', ['python', '-B', '-m', 'unittest', 'main.py'], filename='main.py')

AIDER_ROOT = Path('data/aider_plg/unproc/test')
async def test_aider(code: str, test: str) -> bool | None:
    problem, src_file, test_file = test.split('\t')
    aider_dir = AIDER_ROOT / problem

    if test.startswith('java'):
        return await run_script(code, ['gradle', 'clean', 'build'],
            aider_dir=aider_dir, aider_file=src_file, sandbox=False)
    elif test.startswith('python'):
        return await run_script(code, ['python', '-B', '-m', 'unittest', test_file],
            aider_dir=aider_dir, aider_file=src_file)
    elif test.startswith('cpp'):
        return await run_script(code, ['cmake', '--build', 'build'],
            compile_cmd='cmake -B build -S . -DEXERCISM_RUN_ALL_TESTS=ON', aider_dir=aider_dir, aider_file=src_file)

    raise RuntimeError(f'Unexpected test suite: {test}')

async def test_apps(code: str, test: str):
    ios: list[tuple[str, str]] = json.loads(decompress_apps(test))
    results = await asyncio.gather(*[
        run_script(code, ['python', '-B', 'main.py'], stdin, gold, filename='main.py')
        for stdin, gold in ios
    ])

    return None if None in results else all(results)

async def test_lcb(code: str, test: str):
    ios: list[dict[str, str]] = unzip_lcb(test)
    results = await asyncio.gather(*[
        run_script(
            code, ['./main'], io['input'], io['output'],
            'g++ main.cpp -o main -O2 -std=c++17', filename='main.cpp'
        ) for io in ios
    ])

    return None if None in results else all(results)
