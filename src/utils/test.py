import asyncio, os, shutil
from asyncio.subprocess import PIPE
from signal import SIGKILL
from asyncio import Semaphore
from tempfile import TemporaryDirectory as TempDir
from tqdm.asyncio import tqdm
from pathlib import Path

from utils.log import log

def save(content: str, filename: str):
    with open(filename, 'w') as fout:
        print(content, file=fout)

def check_output(stdout: str, gold_out: str | None):
    if not gold_out:
        return True

    out, gold = map(lambda x: x.rstrip().split('\n'), [stdout, gold_out])
    return len(out) == len(gold) and all(l1.rstrip() == l2.rstrip() for l1, l2 in zip(out, gold))

sem = Semaphore(15)
CPU_TIME_LIMIT = 5
MEM_LIMIT_KB = 12 * 2 ** 20 # 12 GB
os.makedirs('tmp', exist_ok=True)

async def run_cmd(cmd: list[str], code: str, note: str, compile: bool, stdin: str | None=None, gold: str | None=None):
    'Runs the command. Returns exit status upon self-termination, and None upon being killed.'
    proc = await asyncio.create_subprocess_exec(*cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE, start_new_session=True) # start a new process group
    try:
        stdin_bytes = stdin.encode() if stdin else None
        results = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=15) # lenient cap for real time
        stdout, stderr = map(lambda x: x.decode(), results)

        if not proc.returncode and check_output(stdout, gold):
            return True

        if compile:
            tqdm.write(f'!!! Compilation Error: {stderr}')

        await log([
            ('exit-code', str(proc.returncode)),
            ('gold', gold or ''),
            ('stdout', stdout),
            ('stderr', stderr),
            ('source', code)
        ], note, compile)
        return False

    except Exception as e:
        await log([
            ('exception', f'{type(e)}: {e}'),
            ('source', code)
        ], note, compile)
        return None

    finally:
        try:
            if proc.returncode is None:
                tqdm.write(f'... Killing {proc.pid} during {"compilation" if compile else "unit testing"} ...')
                os.killpg(proc.pid, SIGKILL) # killing the process itself might be insufficient; we kill the entire group
                await asyncio.wait_for(proc.wait(), timeout=3)

        except Exception as e:
            if not isinstance(e, ProcessLookupError):
                tqdm.write(f'!!!!!!!! Unexpected error during process termination: ({type(e)}) {e}')

async def run_script(code: str, command: list[str], stdin: str | None=None, gold: str | None=None, compile_cmd: str='true', *, filename: str | None=None, aider_dir: Path | None=None, aider_file: str | None=None, sandbox: bool=True):
    'Executes test and returns status; returns None upon compilation error or timeout'
    async with sem:
        with TempDir(dir='./tmp') as temp_dir:
            work_dir = os.path.abspath(temp_dir)

            if filename:
                save(code, f'{work_dir}/{filename}')

            else:
                assert aider_dir, 'run_script(): directory not provided'
                assert aider_file, 'run_script(): aider source filename not provided'
                work_dir = str(shutil.copytree(aider_dir, Path(work_dir) / aider_dir.name))
                save(code, f'{work_dir}/{aider_file}')

            comp_cmd = ['bash', '-c', f'cd {work_dir} && {compile_cmd}']
            sandbox_cmd = [
                # f'ulimit -t {CPU_TIME_LIMIT} &&', # strict cap on CPU time; causes weird crashes on ubuntu 20.04
                f'ulimit -v {MEM_LIMIT_KB} &&', # strict RAM cap
                'bwrap',
                '--ro-bind', '/', '/', # read-only access to /
                '--bind', '/tmp', '/tmp',
                '--bind', work_dir, work_dir, # read-write access to /tmp and working dir
            ]
            cmd = [
                'bash',
                '-c',
                ' '.join([
                    'unset DISPLAY &&', # remove display to disable the annoying plt.show()
                    f'cd {work_dir} &&'
                ] + (sandbox_cmd if sandbox else []) + command)
            ]

            if not await run_cmd(comp_cmd, code, work_dir, True):
                return None # Compilation Error

            return await run_cmd(cmd, code, work_dir, False, stdin, gold)
