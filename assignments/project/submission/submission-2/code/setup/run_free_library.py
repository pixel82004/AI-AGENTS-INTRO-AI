"""Fail-closed initial-library driver. No paid fallback; technical JSON only."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import sys
import time
import tomllib

SETUP = Path(__file__).resolve().parent
AGENT = SETUP.parent / 'agent'
HELD_OUT = '2510.13626'

def check_config(raw):
    if (raw.get('base_url') != 'https://openrouter.ai/api/v1'
            or not re.fullmatch(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+:free', str(raw.get('model', '')))
            or 'api_key' in raw or raw.get('api_key_env') != 'OPENROUTER_API_KEY'):
        raise ValueError('free-only configuration rejected')
    if type(raw.get('context')) is not int or raw['context'] < 2048:
        raise ValueError('invalid context')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def verify_manifest(papers, report, folder):
    eligible = [r for r in report if r.get('ok') is True and r.get('held_out') is False
                and not str(r.get('version', '')).startswith(HELD_OUT)]
    if len(papers) != 30 or len(eligible) != 30 or len({p['id'] for p in papers}) != 30:
        raise ValueError('exact initial 30 required')
    by_version = {r['version']: r for r in eligible}
    if len(by_version) != 30:
        raise ValueError('duplicate download versions')
    for p in papers:
        ident = p['id']
        if ident == HELD_OUT or not re.fullmatch(r'\d{4}\.\d{4,5}', ident):
            raise ValueError('held-out or malformed identifier rejected')
        if not re.fullmatch(re.escape(ident) + r'v[1-9][0-9]*', p['version']):
            raise ValueError('version mismatch')
        r = by_version.get(p['version'])
        if (not r or p['origin'] != 'https://arxiv.org/pdf/' + p['version']
                or r['url'] != p['origin'] or r['sha256'] != p['sha256']
                or not re.fullmatch(r'[a-f0-9]{64}', p['sha256'])
                or digest(Path(folder) / (ident + '.pdf')) != p['sha256']):
            raise ValueError('PDF provenance mismatch')
    return papers


def plan(papers, limit, state, resume, fp, checkpoint):
    if type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError('limit must be 1..30')
    if state is None:
        if resume:
            raise ValueError('no prior batch state')
        return papers[:limit]
    if not resume or state['fingerprint'] != fp or state['checkpoint'] != checkpoint:
        raise ValueError('resume fingerprint or current checkpoint differs')
    if any(p['status'] == 'running' for p in state['papers']):
        raise ValueError('interrupted in-flight ingestion requires manual review')
    success = {p['id']: p for p in state['papers'] if p['status'] == 'success'}
    for p in papers:
        if p['id'] in success and success[p['id']]['sha256'] != p['sha256']:
            raise ValueError('successful PDF hash changed')
    return [p for p in papers[:limit] if p['id'] not in success]


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def safe_error(exc):
    # Deliberately discard exception text, request bodies, provider bodies and quotes.
    status = None
    seen = set()
    current = exc
    while current and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, 'status_code', None)
        if isinstance(code, int):
            status = code
        current = current.__cause__ or current.__context__
    return {'error_type': type(exc).__name__, 'status_code': status,
            'message': 'Rate limited; stopped without retry.' if status == 429 else
                       'Operation failed; details suppressed to protect paper content and credentials.'}


def run_batch(papers, state, folder, ingest_one, checkpoint, observe=None):
    folder = Path(folder)
    def save(record):
        state['papers'] = [r for r in state['papers'] if r['id'] != record['id']] + [record]
        state['checkpoint'] = checkpoint()
        atomic_json(folder / 'batch-state.json', state)
        with (folder / 'batch-events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    for paper in papers:
        record = {'id': paper['id'], 'sha256': paper['sha256'], 'status': 'running'}
        save(record)
        started = time.monotonic()
        try:
            outcome = ingest_one(paper)
            record = {**record, **outcome, 'status': 'success'}
        except Exception as exc:
            record = {**record, **safe_error(exc), 'status': 'failed'}
        if observe is not None:
            record.update(observe())
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        save(record)
        if record['status'] != 'success':
            return 1
    return 0


def check_catalog(model, catalog, endpoints):
    from decimal import Decimal
    matches = [r for r in catalog['data'] if r['id'] == model]
    candidates = endpoints['data']['endpoints']
    if len(matches) != 1 or not candidates:
        raise ValueError('model or endpoint absent')
    for row in [matches[0], *candidates]:
        prices = row.get('pricing', {})
        if not {'prompt', 'completion'} <= prices.keys():
            raise ValueError('missing pricing')
        if any(Decimal(str(v)) != 0 for v in prices.values()):
            raise ValueError('nonzero or unknown pricing rejected')
        if 'tools' not in row.get('supported_parameters', []):
            raise ValueError('tool support required')


def check_coverage(paper, rows, nonpaper, returned, errors):
    correct = [r for r in rows if r.get('arxiv_id') == paper['id']
               and r.get('media') == paper['sha256'] and r.get('title')
               and r.get('version') == paper['version'][len(paper['id']):]]
    if len(correct) != 1 or nonpaper < 1 or returned < 2 or errors:
        raise ValueError('nonempty correct grounded coverage required')


def provider_settings(raw, settings):
    settings = dict(settings)
    if raw['model'].startswith('nvidia/') and raw.get('reasoning_effort') == 'none':
        settings['extra_body'] = {**settings.get('extra_body', {}), 'reasoning': {'enabled': False}}
    return settings


def key_from_private_environment():
    value = os.environ.get('OPENROUTER_API_KEY')
    if not value and sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
            value, _ = winreg.QueryValueEx(key, 'OPENROUTER_API_KEY')
    if not value:
        raise ValueError('private key unavailable')
    return value


def live_catalog(model, folder, timeout):
    import urllib.request
    from urllib.parse import quote
    results = []
    for suffix in ('models', 'models/' + quote(model, safe='/:') + '/endpoints'):
        request = urllib.request.Request('https://openrouter.ai/api/v1/' + suffix,
                                         headers={'Accept': 'application/json'})
        with urllib.request.urlopen(request, timeout=min(timeout, 30)) as response:
            results.append(json.load(response))
    check_catalog(model, *results)
    atomic_json(folder / 'batch-catalog.json', {'checked_at_unix': time.time(),
                'catalog': results[0], 'endpoints': results[1]})
    return results


def source_hashes():
    import importlib.metadata
    import kdb_tools
    hashes = {str(p.relative_to(AGENT)): digest(p) for p in sorted((AGENT / 'kdbagent').glob('*.py'))}
    hashes['runner'] = digest(__file__)
    hashes['uv.lock'] = digest(AGENT / 'uv.lock')
    # Include supplied guards, tools, schema and validation implementation.
    for p in sorted(Path(kdb_tools.__file__).parent.rglob('*.py')):
        hashes['kdb_tools/' + str(p.relative_to(Path(kdb_tools.__file__).parent))] = digest(p)
    for name in ('pydantic-ai-slim', 'kdb-tools', 'physical-ai-kdb', 'openai'):
        hashes['package/' + name] = importlib.metadata.version(name)
    return hashes


def lake_counts(ctx):
    return {t: ctx.lake.con.execute('SELECT count(*) FROM "' + t + '"').fetchone()[0]
            for t in ('papers', 'models', 'datasets', 'trained_on', 'results', 'contested', 'analyses', 'computations')}


def data_checkpoint(ctx, build):
    # Snapshot catches committed lake edits; content hashes catch out-of-band edits.
    files = {}
    for directory in (build / 'kdb', build / 'lake/data'):
        for p in sorted(directory.rglob('*')):
            if p.is_file():
                files[str(p.relative_to(build))] = digest(p)
    return fingerprint({'snapshot': ctx.lake.snapshot(), 'counts': lake_counts(ctx), 'files': files})


def run_live(args, build, raw, papers):
    from kdb_tools import config
    from kdb_tools.validate import validate
    from kdb_tools.ground import ground
    from kdb_tools.actions.objects import read_row
    from kdbagent import ingest
    from kdbagent.lake import open_context, lake_config
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel as PydanticOpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    output = sys.stdout
    def emit(event):
        print(json.dumps(event), file=output, flush=True)
    options = {n: getattr(args, n) for n in ('pages_per_chunk', 'request_output_tokens',
                                           'cumulative_output_tokens', 'timeout_seconds')}
    ingest._validate_options(raw['context'], **options)
    # Do not permit the loader to attach the main lake or a remote storage service.
    lc = lake_config(build / 'kdb.toml')
    for path in (Path(lc.catalog), Path(lc.data_path)):
        if not path.resolve().is_relative_to(build):
            raise ValueError('lake storage escapes isolated build')
    key = key_from_private_environment()
    # Construct config without mutating process environment or persisting the key.
    cfg = config.Config(base_url=raw['base_url'], model=raw['model'], context=raw['context'],
                        api_key=key, reasoning_effort=raw.get('reasoning_effort'))
    settings = provider_settings(raw, config.settings_from(cfg))
    sources = source_hashes()
    fp = fingerprint({'config': raw, 'settings': settings, 'source': sources,
                      'options': options, 'papers': [{k: p[k] for k in ('id', 'version', 'origin', 'sha256')} for p in papers]})
    ctx = open_context(build / 'kdb.toml', build / 'kdb', model=cfg.model)
    try:
        checkpoint = lambda: data_checkpoint(ctx, build)
        state_path = build / 'batch-state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else None
        pending = plan(papers, args.limit, state, args.resume, fp, checkpoint())
        if state is None:
            state = {'schema_version': 1, 'fingerprint': fp, 'source_hashes': sources,
                     'model': cfg.model, 'options': options, 'checkpoint': checkpoint(), 'papers': []}
        # Public metadata verification immediately precedes any private model call.
        live_catalog(cfg.model, build, args.timeout_seconds)
        client = AsyncOpenAI(api_key=key, base_url=cfg.base_url, max_retries=0,
                             timeout=float(args.timeout_seconds))
        class ProgressModel(PydanticOpenAIChatModel):
            quota_hit = False
            async def request(self, messages, model_settings, model_request_parameters):
                if self.quota_hit:
                    raise RuntimeError('quota latch: no retry permitted')
                start = time.monotonic()
                emit({'event': 'model_request_started'})
                try:
                    response = await super().request(messages, model_settings, model_request_parameters)
                except Exception as exc:
                    details = safe_error(exc)
                    if details['status_code'] == 429:
                        self.quota_hit = True
                    emit({'event': 'model_request_failed', 'elapsed_seconds': round(time.monotonic() - start, 3), **details})
                    raise
                emit({'event': 'model_request_completed', 'input_tokens': response.usage.input_tokens,
                      'output_tokens': response.usage.output_tokens,
                      'tool_names': [p.tool_name for p in response.parts if getattr(p, 'part_kind', '') == 'tool-call'],
                      'elapsed_seconds': round(time.monotonic() - start, 3)})
                return response
        model = ProgressModel(cfg.model, provider=OpenAIProvider(openai_client=client))
        agent = ingest.make_agent(model, root=build / 'kdb', settings=settings)
        observed = {'returned_rows': None}
        def ingest_one(p):
            observed['returned_rows'] = None
            if source_hashes() != sources or tomllib.loads((build / 'kdb.toml').read_text()) != raw:
                raise ValueError('source or config changed during run')
            if digest(build / 'kdb/papers' / (p['id'] + '.pdf')) != p['sha256'] or p['id'] == HELD_OUT:
                raise ValueError('paper changed or held out')
            result = ingest.ingest(ctx, build / 'kdb/papers' / (p['id'] + '.pdf'), agent,
                                   context=cfg.context, origin=p['origin'], **options)
            observed['returned_rows'] = len(result.rows)
            # Inspect only identity/coverage metadata; never emit records or findings.
            cur = ctx.lake.con.execute('SELECT arxiv_id,version,media,title FROM papers WHERE arxiv_id = ?', [p['id']])
            rows = [dict(zip([d[0] for d in cur.description], row)) for row in cur.fetchall()]
            nonpaper = 0
            for reference in result.rows:
                table, iri = reference.split('/', 1)
                if table != 'papers' and table in ('models', 'datasets', 'trained_on', 'results', 'contested'):
                    actual = read_row(ctx, table, iri)
                    if actual and any(e.get('sha256') == p['sha256'] for e in (actual.get('evidence') or [])):
                        nonpaper += 1
            validation = validate(ctx.root, lake=ctx.lake)
            grounding = ground(ctx.root, lake=ctx.lake, store=ctx.store)
            errors = validation.errors + grounding.errors + len(result.checked.errors)
            check_coverage(p, rows, nonpaper, len(result.rows), errors)
            return {'returned_rows': len(result.rows), 'nonpaper_coverage_rows': nonpaper,
                    'snapshot': ctx.lake.snapshot(), 'counts': lake_counts(ctx),
                    'validation': {'errors': validation.errors, 'warnings': validation.warnings},
                    'grounding': {'errors': grounding.errors, 'warnings': grounding.warnings}}
        # All incidental library stdout/stderr is discarded, not stored as raw paper text.
        previous_logging = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                return run_batch(pending, state, build, ingest_one, checkpoint,
                                 observe=lambda: {**observed, 'snapshot': ctx.lake.snapshot(), 'counts': lake_counts(ctx)})
        finally:
            logging.disable(previous_logging)
    finally:
        ctx.lake.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1, help='initial prefix size, 1..30; not additional papers')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--offline-preflight', action='store_true', help='hash/config checks only; no lake, key or network')
    parser.add_argument('--download-report', type=Path, default=SETUP / 'download-report.json')
    parser.add_argument('--pages-per-chunk', type=int, default=3)
    parser.add_argument('--request-output-tokens', type=int, default=8192)
    parser.add_argument('--cumulative-output-tokens', type=int, default=24576)
    parser.add_argument('--timeout-seconds', type=int, default=180)
    args = parser.parse_args(argv)
    try:
        build = args.build.resolve(strict=True)
        if not build.is_relative_to(SETUP.resolve()) or build == SETUP.resolve():
            raise ValueError('build must be isolated under setup')
        raw = tomllib.loads((build / 'kdb.toml').read_text(encoding='utf-8'))
        check_config(raw)
        sys.path.insert(0, str(AGENT))
        from kdbagent import ingest
        ingest._validate_options(raw['context'], **{n: getattr(args, n) for n in ingest.OPTION_BOUNDS})
        if not 1 <= args.limit <= 30:
            raise ValueError('limit must be 1..30')
        manifest = json.loads((build / 'run-state.json').read_text())
        papers = verify_manifest(manifest['papers'], json.loads(args.download_report.read_text()), build / 'kdb/papers')
        if args.offline_preflight:
            print(json.dumps({'status': 'offline_preflight_passed', 'verified_pdf_hashes': len(papers),
                              'selected_prefix': args.limit, 'model_requests': 0, 'live_eligibility_verified': False}))
            return 0
        lock = build / 'batch-runner.lock'
        # O_EXCL lock: no concurrent process can run this driver on the same build.
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return run_live(args, build, raw, papers)
        finally:
            lock.unlink()
    except Exception as exc:
        print(json.dumps({'status': 'blocked_or_failed', **safe_error(exc)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
