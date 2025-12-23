import os
from datetime import datetime
from asyncio import Lock
from atexit import register

os.makedirs('logs', exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
LOG_PATH = f'logs/{timestamp}.log'

log_lock = Lock()
log_file = open(LOG_PATH, 'w')

def _close_logging():
    log_file.close()

register(_close_logging)

async def log(groups: list[tuple[str, str]], note: str, compile: bool):
    async with log_lock:
        for src, info in groups:
            print(f"------------ {note} {"compiler" if compile else ""} {src} ------------\n{info.strip()}\n", file=log_file)
