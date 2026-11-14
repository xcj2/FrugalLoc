"""Execute one existing runner with request accounting installed before imports."""
import json
import hashlib
import os
from pathlib import Path
import runpy
import sys

credential=sys.stdin.readline().strip()
if not credential:raise RuntimeError('No credential on stdin')
os.environ['OPENAI_API_KEY']=credential
credential=None
from telemetry import Ledger, Tracker, TrackedStream

# Diagnostic data only: preserve the actual generation finish reason without
# changing any request, sampling parameter, prompt, retry, or token accounting.
_tracked_next=TrackedStream.__next__
def _next_with_finish_reason(self):
    chunk=_tracked_next(self)
    for choice in getattr(chunk,'choices',[]) or []:
        reason=getattr(choice,'finish_reason',None)
        if reason:self.tracker.ledger.emit('request_finish_reason',request_id=self.rid,finish_reason=reason)
    return chunk
TrackedStream.__next__=_next_with_finish_reason


def main():
    adapter, script, *arguments = sys.argv[1:]
    sys.path.insert(0, adapter)
    sys.path.insert(0, str(Path(script).resolve().parent))
    context = json.loads(os.environ['COST_CONTEXT'])
    tracker = Tracker(Ledger(os.environ['COST_LEDGER'], context))
    from openai.resources.chat.completions import Completions
    if os.environ.get('FRUGALLOC_OFFLINE') == '1':
        def forbidden_request(*a, **kw):
            raise RuntimeError('API calls prohibited during offline validation')
        Completions.create = forbidden_request
    from model_profiles import wrap_create
    Completions.create = wrap_create(tracker.wrap(Completions.create),os.environ.get('FRUGALLOC_MODEL_PROFILE','qwen'))
    proxy=os.environ.get('FRUGALLOC_HTTP_PROXY')
    if proxy:
        import httpx
        original_client_init=httpx.Client.__init__
        def client_init(self,*a,**kw):
            if 'proxy' not in kw and 'transport' not in kw:kw['proxy']=proxy
            original_client_init(self,*a,**kw)
        httpx.Client.__init__=client_init

    if os.environ.get('COST_LANGUAGE') == 'java':
        sys.argv = [script, *arguments]
        try:
            runpy.run_path(script, run_name='__main__')
        finally:
            tracker.shutdown()
        return

    # Use this exact local instance row instead of downloading/reloading benchmark data.
    # Patch before downstream modules import the helper.
    import swebench_static_stage1 as static
    import pandas as pd
    row = json.loads(Path(os.environ['COST_ROW']).read_text(encoding='utf-8'))
    static.dataset_frame = lambda *a, **kw: pd.DataFrame([row])
    # Trust only this existing experiment repository, only in this process tree.
    repo_cache = Path(os.environ['COST_REPO_CACHE'])
    repo = (repo_cache / row['repo'].replace('/', '__')).resolve()
    if repo_cache.resolve() not in repo.parents:
        raise RuntimeError('Repository path escapes cache')
    index = int(os.environ.get('GIT_CONFIG_COUNT', '0'))
    os.environ.update(GIT_CONFIG_COUNT=str(index + 1))
    os.environ[f'GIT_CONFIG_KEY_{index}'] = 'safe.directory'
    os.environ[f'GIT_CONFIG_VALUE_{index}'] = repo.as_posix()

    # Cost runs require pre-provisioned repository snapshots; no download, cleanup,
    # git checkout, or modification of the user's shared repository is allowed.
    def ready_snapshot(repo_slug, commit, cache_root):
        repo_key = hashlib.sha1(repo_slug.encode('utf-8')).hexdigest()[:10]
        snapshot = Path(cache_root).parent / 'swb_snapshots' / repo_key / commit
        if not (snapshot / '.snapshot_complete').exists():
            raise RuntimeError('Missing prepared base-commit snapshot: ' + str(snapshot))
        return snapshot
    static.ensure_checkout = ready_snapshot
    sys.argv = [script, *arguments]
    try:
        runpy.run_path(script, run_name='__main__')
    finally:
        tracker.shutdown()


if __name__ == '__main__':
    main()
