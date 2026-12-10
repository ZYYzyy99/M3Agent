import contextlib
import datetime
import json
import os
from pathlib import Path
import threading
import time

from .config import ROOT

_lock = threading.Lock()


def record(stage, **fields):
    path = Path(os.environ.get('M3_METRICS_PATH', ROOT / 'output/runtime/metrics.jsonl'))
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'stage': stage, **fields}
    with _lock, path.open('a') as f:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')


@contextlib.contextmanager
def timed(stage, **fields):
    begin = time.perf_counter()
    try:
        yield
    except BaseException as exc:
        record(stage, ok=False, seconds=time.perf_counter() - begin,
               error_type=type(exc).__name__, **fields)
        raise
    else:
        record(stage, ok=True, seconds=time.perf_counter() - begin, **fields)
