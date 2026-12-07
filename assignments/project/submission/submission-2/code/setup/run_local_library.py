"""Sequential loopback-only ingestion. Fresh native extraction; conservative partial writes.

No candidate-report promotion, remote endpoints, or inferred coverage authorization.
Successful page payloads are durable and revalidated, not re-requested on resume.
A populated partial lake is NOT a semantically reviewed/completed paper.
"""
from pathlib import Path
import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import time
import tomllib
from urllib.parse import urlsplit

SETUP = Path(__file__).resolve().parent
AGENT = SETUP.parent / 'agent'
sys.path.insert(0, str(AGENT))
from run_free_library import (digest, fingerprint, atomic_json, safe_error,
                              verify_manifest, source_hashes, lake_counts, data_checkpoint)
HELD_OUT = '2510.13626'


def check_config(raw):
    u = urlsplit(raw.get('base_url', ''))
    if (u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost', '::1')
            or u.username or u.password or u.path != '/v1' or u.query or u.fragment
            or u.port != 11434 or raw.get('model') != 'qwen3.5:4b-q4_K_M'
            or 'api_key' in raw):
        raise ValueError('only the configured loopback Ollama model is permitted')
    if type(raw.get('context')) is not int or not 2048 <= raw['context'] <= 32768:
        raise ValueError('context outside local bounds')


def check_paper(p):
    ident = p['id']
    if ident == HELD_OUT or not re.fullmatch(r'\d{4}\.\d{4,5}', ident):
        raise ValueError('held-out/malformed ID rejected')
    if not re.fullmatch(re.escape(ident) + r'v[1-9][0-9]*', p['version']):
        raise ValueError('version mismatch')


@contextlib.contextmanager
def exclusive(build):
    lock = Path(build) / 'local-runner.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink()


def validate_output(paper, pages, out):
    """Repeat the supplied nested evidence and exact geometry/identity guards on cache."""
    from kdb_tools.agent import Chunk, evidence, problems_with
    from kdbagent.ingest_evidence import evidence_refs
    from kdb_tools.validate import normalize_name
    problems = problems_with(Chunk(paper.pdf, pages), list(evidence(out)))
    if problems:
        raise ValueError('cached evidence fails supplied document/page validation')
    for item in out.facts + ([out.paper] if out.paper else []):
        refs = evidence_refs(paper, item)
        if item is out.paper:
            text = ' '.join(r['quote'] for r in refs)
            if (normalize_name(item.title) not in normalize_name(text)
                    or item.arxiv_id not in text
                    or (item.version and item.arxiv_id + item.version not in text)
                    or item.arxiv_id != paper.identity
                    or (item.version and item.version != paper.version)):
                raise ValueError('identity/title evidence conflicts')


def valid_subset(ctx, paper, facts):
    """Dependencies first; reject only invalid facts, never relax the planner."""
    from kdbagent.ingest_preflight import preflight_rows
    kept, rejected = [], []
    for index, fact in sorted(enumerate(facts), key=lambda pair: pair[1].kind not in ('model', 'dataset', 'benchmark')):
        try:
            # No whole-paper absence audit exists in this workflow.
            if fact.kind == 'result' and (fact.trials_reported is not True or fact.trials is None):
                raise ValueError('unknown trials require whole-paper absence audit')
            preflight_rows(ctx, paper, kept + [fact])
            kept.append(fact)
        except (ValueError, KeyError) as exc:
            rejected.append({'index': index, 'page': fact.page, 'kind': fact.kind,
                             'error_type': type(exc).__name__, 'reason': 'writer/evidence/ontology contract deferred'})
    return kept, rejected


def process_paper(ctx, info, folder, extractor, *, resume=False, run_fingerprint='',
                  timeout_seconds=900, checkpoint=None):
    """Extractor is the actual user-program page extraction, injectable for fiction tests."""
    from kdbagent import ingest
    from pypdf import PdfReader
    from kdb_tools.validate import normalize_name
    from kdb_tools.validate import validate
    from kdb_tools.ground import ground
    check_paper(info)
    folder = Path(folder)
    pdf = ctx.root / 'papers' / (info['id'] + '.pdf')
    if digest(pdf) != info['sha256']:
        raise ValueError('immutable PDF hash mismatch')
    state_path = folder / ('local-' + info['id'] + '.json')
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    fp = fingerprint({'run': run_fingerprint, 'paper': info})
    if state is not None:
        if not resume or state['fingerprint'] != fp:
            raise ValueError('explicit matching resume required')
        if state['status'] in ('extracting', 'writing') or any(c['status'] == 'running' for c in state['chunks'].values()):
            raise ValueError('in-flight state cannot be resumed; operator review required')
        if checkpoint and state['checkpoint'] != checkpoint():
            raise ValueError('lake/bundle checkpoint changed')
    else:
        if resume:
            # A new paper in a resumed prefix has no existing chunks to reuse.
            resume = False
        state = {'schema_version': 1, 'fingerprint': fp, 'paper_sha256': info['sha256'],
                 'status': 'pending', 'chunks': {}, 'attempt': 0, 'complete': False}
    def save():
        if checkpoint:
            state['checkpoint'] = checkpoint()
        atomic_json(state_path, state)
    state['attempt'] += 1
    state['status'] = 'extracting'
    save()
    started = time.monotonic()
    paper = ingest.register(ctx, pdf, info['origin'])
    if paper.identity != info['id'] or paper.version != info['version'][len(info['id']):]:
        raise ValueError('PDF header does not match exact manifest identity/version')
    total = len(PdfReader(pdf).pages)
    if total != info['pages']:
        raise ValueError('manifest page count differs')
    try:
        for page in range(1, total + 1):
            key = str(page)
            old = state['chunks'].get(key)
            if old and old['status'] == 'validated':
                if fingerprint(old['output']) != old['output_sha256']:
                    raise ValueError('cached chunk checksum mismatch')
                validate_output(paper, [page], ingest.ChunkFacts.model_validate(old['output']))
                continue
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                state['chunks'][key] = {'status': 'deferred', 'reason': 'whole-paper deadline'}
                save()
                continue
            # Replace failed state before calling the model; never reuse older successes.
            state['chunks'][key] = {'status': 'running', 'attempt': state['attempt']}
            save()
            try:
                out = extractor(paper, page, min(90, remaining))
                validate_output(paper, [page], out)
                payload = out.model_dump(mode='json')
                state['chunks'][key] = {'status': 'validated', 'attempt': state['attempt'],
                    'output': payload, 'output_sha256': fingerprint(payload),
                    'facts': len(out.facts)}
            except Exception as exc:
                state['chunks'][key] = {'status': 'failed', 'attempt': state['attempt'], **safe_error(exc)}
            save()
        facts = []
        for key, chunk in state['chunks'].items():
            if chunk['status'] != 'validated':
                continue
            out = ingest.ChunkFacts.model_validate(chunk['output'])
            validate_output(paper, [int(key)], out)
            if out.paper:
                if paper.title and normalize_name(paper.title) != normalize_name(out.paper.title):
                    # Preserve strict identity behavior; do not pick a convenient title.
                    chunk['status'] = 'failed'
                    chunk.pop('output', None)
                    chunk['reason'] = 'title conflicts with PDF metadata'
                    continue
                paper.title = out.paper.title
            facts.extend(out.facts)
        kept, rejected = valid_subset(ctx, paper, facts)
        state['reject_audit'] = rejected
        state['accepted_facts'] = len(kept)
        state['extracted_facts'] = len(facts)
        state['status'] = 'writing'
        save()
        rows = []
        if kept and paper.title and paper.identity:
            rows = ingest.write_rows(ctx, paper, kept)
        checks = ingest.check(ctx, rows)
        validation = validate(ctx.root, lake=ctx.lake)
        grounding = ground(ctx.root, lake=ctx.lake, store=ctx.store)
        errors = len(checks.errors) + validation.errors + grounding.errors
        state.update(status='partial' if rows and not errors else 'failed', complete=False,
                     coverage_review_complete=False, semantic_review_pending=True,
                     coverage_note='Each target page requested all fact kinds. Empty outputs are not absence audits. '
                                   'No complete-paper or trial-absence certification exists; unsupported facts deferred.',
                     written_rows=len(rows), counts=lake_counts(ctx),
                     validation={'errors': validation.errors, 'warnings': validation.warnings},
                     grounding={'errors': grounding.errors, 'warnings': grounding.warnings},
                     check_errors=len(checks.errors),
                     elapsed_seconds=round(time.monotonic() - started, 3))
        save()
        if digest(pdf) != info['sha256']:
            raise ValueError('source PDF mutated')
        return {k: state[k] for k in ('status', 'complete', 'accepted_facts', 'extracted_facts',
            'written_rows', 'counts', 'validation', 'grounding', 'elapsed_seconds')} | {
            'validated_pages': sum(c['status'] == 'validated' for c in state['chunks'].values()),
            'failed_pages': sum(c['status'] == 'failed' for c in state['chunks'].values()),
            'deferred_pages': sum(c['status'] == 'deferred' for c in state['chunks'].values()),
            'rejected_facts': len(rejected), 'total_pages': total}
    except BaseException:
        # A normal exception is recoverable only before writer side effects; writing
        # failures stay fail-closed for operator review, not automatic re-promotion.
        if state['status'] != 'writing':
            state['status'] = 'failed'
        save()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--offline-preflight', action='store_true')
    parser.add_argument('--timeout-seconds', type=int, default=900)
    args = parser.parse_args(argv)
    output = sys.stdout
    def emit(value):
        print(json.dumps(value), file=output, flush=True)
    try:
        build = args.build.resolve(strict=True)
        if not build.is_relative_to(SETUP) or build == SETUP or build.is_symlink():
            raise ValueError('isolated build must be inside setup')
        if type(args.limit) is not int or not 1 <= args.limit <= 30 or not 1 <= args.timeout_seconds <= 900:
            raise ValueError('invalid bounded prefix/deadline')
        raw = tomllib.loads((build / 'kdb.toml').read_text())
        check_config(raw)
        manifest = json.loads((build / 'papers-manifest.json').read_text())
        verification = {r['version']: r for r in json.loads((SETUP / 'verification.json').read_text())['papers']}
        downloads = {r['version']: r for r in json.loads((SETUP / 'download-report.json').read_text()) if r.get('ok') is True}
        papers = []
        for item in manifest:
            version = item['version']
            ident = re.sub(r'v[1-9][0-9]*$', '', version)
            p = {**item, 'id': ident, 'pages': verification[version]['pages']}
            check_paper(p)
            source = downloads[version]
            if (p['origin'] not in ('https://arxiv.org/abs/' + version, 'https://arxiv.org/pdf/' + version)
                    or source['url'] != 'https://arxiv.org/pdf/' + version
                    or source.get('held_out') is not False
                    or p['sha256'] != source['sha256']
                    or p['sha256'] != verification[version]['sha256']
                    or Path(p['path']).resolve() != (build / 'kdb/papers' / (ident + '.pdf')).resolve()
                    or digest(p['path']) != p['sha256']):
                raise ValueError('immutable manifest/download provenance mismatch')
            papers.append(p)
        if len(papers) != 30 or len({p['id'] for p in papers}) != 30:
            raise ValueError('exact unique eligible initial 30 required')
        from kdbagent import ingest
        from kdbagent.lake import open_context, lake_config
        lc = lake_config(build / 'kdb.toml')
        for path in (Path(lc.catalog), Path(lc.data_path)):
            if not path.resolve().is_relative_to(build):
                raise ValueError('lake path escapes isolated build')
        sources = source_hashes()
        sources['local_runner'] = digest(__file__)
        fp = fingerprint({'config': raw, 'sources': sources, 'deadline': args.timeout_seconds,
                          'request_output': 4096, 'request_limit': 20, 'page_timeout': 90})
        if args.offline_preflight:
            emit({'status': 'offline_preflight_passed', 'verified_pdf_hashes': len(papers), 'model_requests': 0})
            return 0
        # Explicit proxy-disabled client: no inherited proxy or hosted fallback.
        # The pinned SDK in this environment uses httpx2 (not legacy httpx).
        import httpx2 as httpx
        from openai import AsyncOpenAI
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.ollama import OllamaProvider
        from pydantic_ai.usage import RunUsage, UsageLimits
        from kdb_tools.agent import Chunk, pdf_chunks
        from kdbagent.ingest_budget import RequestBudget
        from kdbagent.ingest_prompt import prepare
        with exclusive(build):
            ctx = open_context(build / 'kdb.toml', build / 'kdb', model=raw['model'])
            try:
                # Verify target has the expected local model without requesting paper analysis.
                with httpx.Client(trust_env=False, timeout=5, follow_redirects=False) as probe:
                    response = probe.get(raw['base_url'][:-3] + '/api/tags')
                    response.raise_for_status()
                    if raw['model'] not in [m['name'] for m in response.json()['models']]:
                        raise ValueError('configured local model absent')
                client = AsyncOpenAI(api_key='local', base_url=raw['base_url'], max_retries=0,
                    timeout=90, http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=90))
                telemetry = {'requests': 0, 'input_tokens': 0, 'output_tokens': 0}
                class ProgressModel(OpenAIChatModel):
                    async def request(self, *a, **kw):
                        telemetry['requests'] += 1
                        emit({'event': 'model_request_started', 'request': telemetry['requests']})
                        start = time.monotonic()
                        try:
                            r = await super().request(*a, **kw)
                        except Exception as exc:
                            emit({'event': 'model_request_failed', **safe_error(exc)})
                            raise
                        telemetry['input_tokens'] += r.usage.input_tokens
                        telemetry['output_tokens'] += r.usage.output_tokens
                        emit({'event': 'model_request_completed', 'seconds': round(time.monotonic()-start, 2),
                              'input_tokens': r.usage.input_tokens, 'output_tokens': r.usage.output_tokens})
                        return r
                model = ProgressModel(raw['model'], provider=OllamaProvider(openai_client=client))
                agent = ingest.make_agent(model, native_output=True, retries=1,
                    settings={'temperature': 0, 'max_tokens': 4096, 'openai_reasoning_effort': 'none'})
                previous_logging = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
                try:
                    for info in papers[:args.limit]:
                        usage = RunUsage()
                        def extract_page(paper, page, seconds):
                            if source_hashes() | {'local_runner': digest(__file__)} != sources:
                                raise ValueError('source changed during ingestion')
                            if tomllib.loads((build / 'kdb.toml').read_text()) != raw or digest(paper.pdf) != info['sha256']:
                                raise ValueError('config/PDF changed')
                            # Read only this original page through the supplied program.
                            chunk, text = next((c, p) for c, p in pdf_chunks(paper.pdf, 1) if c.pages == [page])
                            prompt = prepare(ctx, paper.pdf, [page], text)
                            prompt += '\nReturn model/dataset/training/result facts only when fully explicit. '
                            prompt += 'Unknown trials or unsupported numeric/table conditions must be omitted, never guessed. '
                            prompt += 'An empty output is partial, never a paper-wide absence claim.'
                            deps = Chunk(paper.pdf, [page])
                            deps.ingest_context = raw['context']
                            return agent.run_sync(prompt, deps=deps, usage=usage,
                                model_settings={'max_tokens': 4096, 'timeout': min(75, seconds)},
                                usage_limits=UsageLimits(request_limit=20, tool_calls_limit=0, output_tokens_limit=49152),
                                capabilities=[RequestBudget()], timeout=seconds).output
                        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                            result = process_paper(ctx, info, build, extract_page, resume=args.resume,
                                run_fingerprint=fp, timeout_seconds=args.timeout_seconds,
                                checkpoint=lambda: data_checkpoint(ctx, build))
                        result['telemetry'] = dict(telemetry)
                        result['source_hashes'] = sources
                        atomic_json(build / ('local-' + info['id'] + '-summary.json'), result)
                        emit({'paper_id': info['id'], **result})
                        # Do not silently advance a failed paper. Partial is explicit.
                        if result['status'] == 'failed':
                            return 2
                    return 0
                finally:
                    logging.disable(previous_logging)
            finally:
                ctx.lake.close()
    except Exception as exc:
        emit({'status': 'blocked_or_failed', **safe_error(exc)})
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
