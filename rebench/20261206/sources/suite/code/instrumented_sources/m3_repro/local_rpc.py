"""Persistent JSON-lines workers in separate Python environments."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import threading

from .config import ROOT, ConfigurationError


class LocalWorker:
    def __init__(self, python, module, *, cuda_visible='', timeout=600):
        if not Path(python).is_file():
            raise ConfigurationError('Missing worker Python: ' + str(python))
        self.timeout = timeout
        self.lock = threading.Lock()
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ['M3_REBENCH_CODE']
        env['CUDA_VISIBLE_DEVICES'] = cuda_visible
        env['TOKENIZERS_PARALLELISM'] = 'false'
        env['HF_HUB_OFFLINE'] = '1'
        env['HF_HUB_DISABLE_TELEMETRY'] = '1'
        env['PYANNOTE_METRICS_ENABLED'] = '0'
        env.setdefault('NLTK_DATA', '/home/liangh/.cache/m3-agent/nltk_data')
        prefix = Path(python).resolve().parents[1]
        libraries = [str(prefix/'lib')]
        libraries += [str(p) for p in prefix.glob('lib/python*/site-packages/nvidia/*/lib')]
        env['LD_LIBRARY_PATH'] = os.pathsep.join(libraries + [env.get('LD_LIBRARY_PATH', '')])
        log_path = Path(os.environ['M3_REBENCH_EVENTS']) / (module.rsplit('.', 1)[-1] + '.' + str(os.getpid()) + '.log')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open('a')
        self.process = subprocess.Popen([str(python), '-u', '-m', module],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        atexit.register(self.close)

    def request(self, payload):
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError('Local model worker exited; inspect its runtime log')
            from rebench_telemetry import CONTEXT
            payload = {**payload, '_telemetry_context':CONTEXT.get()}
            self.process.stdin.write(json.dumps(payload, ensure_ascii=True) + '\n')
            self.process.stdin.flush()
            ready, _, _ = select.select([self.process.stdout], [], [], self.timeout)
            if not ready:
                self.close()
                raise TimeoutError('Local model worker timed out')
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError('Local model worker closed its output; inspect its runtime log')
            response = json.loads(line)
            if not response.get('ok'):
                raise RuntimeError('Local model worker: ' + response.get('error', 'unknown error'))
            return response['result']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def serve(handler):
    import contextlib
    import sys
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                from rebench_telemetry import context
                with context(**request.get('_telemetry_context', {})):
                    result = handler(request)
            response = {'ok': True, 'result': result}
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            response = {'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)}
        sys.stdout.write(json.dumps(response, ensure_ascii=True) + '\n')
        sys.stdout.flush()
