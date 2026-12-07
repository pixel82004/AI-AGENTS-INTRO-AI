"""Explicit never-attempted suffix only; no global resume.

Fresh native extraction and conservative partial writes, loopback-only.
No candidate promotion, inferred coverage authorization or checkpoint reuse.
Old attempted states remain untouched; populated partial is not complete.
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
                  timeout_seconds=900, checkpoint=None, title_resolver=None):
    """Extractor is the actual user-program page extraction, injectable for fiction tests."""
    from kdbagent import ingest
    from kdbagent.ingest_budget import IngestBudgetError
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
        if not paper.title and title_resolver is not None:
            from kdbagent.ingest_candidates import validate_candidates
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('paper deadline before identity selection')
            identity = title_resolver(paper, min(45, remaining))
            if not isinstance(identity, ingest.PaperIdentity):
                raise ValueError('title resolver must return a typed identity')
            verified = validate_candidates(pdf, identity, facts=[])
            validate_output(verified, [1], ingest.ChunkFacts(paper=identity, facts=[]))
            if verified.identity != paper.identity or verified.version != paper.version:
                raise ValueError('resolved identity conflicts with manifest/header')
            paper.title = verified.title
            state['identity_resolution'] = identity.model_dump(mode='json')
            save()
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
            except IngestBudgetError as exc:
                # Context/output/request rejection is a failed page, not a
                # validation bypass. No output from that page is reused.
                state['chunks'][key] = {'status': 'failed', 'attempt': state['attempt'], **safe_error(exc)}
            except ValueError:
                raise
            except Exception as exc:
                state['chunks'][key] = {'status': 'failed', 'attempt': state['attempt'], **safe_error(exc)}
            else:
                validate_output(paper, [page], out)
                payload = out.model_dump(mode='json')
                state['chunks'][key] = {'status': 'validated', 'attempt': state['attempt'],
                    'output': payload, 'output_sha256': fingerprint(payload),
                    'facts': len(out.facts)}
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



def select_suffix(papers, start_index, folder):
    """One-based explicit suffix, never reuse or overwrite any attempted target."""
    if type(start_index) is not int or not 1 <= start_index <= 30:
        raise ValueError('start-index must be 1..30')
    selected = papers[start_index - 1:]
    for info in selected:
        if any(Path(folder).glob('local-' + info['id'] + '*')):
            raise ValueError('suffix contains an already attempted paper')
    return selected


def continuation_gate(state, *, reviewed_rejections=()):
    """Only terminal, supplied-check-clean states may precede another attempt."""
    if (state.get('status') not in ('partial', 'failed')
            or state.get('complete') is not False
            or state.get('check_errors') != 0
            or state.get('validation', {}).get('errors') != 0
            or state.get('grounding', {}).get('errors') != 0):
        raise ValueError('unsafe or incompletely checked paper requires review')
    safe_model_errors = {'UnexpectedModelBehavior', 'ModelHTTPError', 'APITimeoutError',
                         'ModelAPIError', 'RunTimedOut', 'IngestBudgetError',
                         'APIConnectionError', 'TimeoutError', 'UsageLimitExceeded',
                         'RateLimitError', 'InternalServerError', 'APIStatusError'}
    for chunk in state.get('chunks', {}).values():
        if chunk.get('status') not in ('validated', 'failed', 'deferred'):
            raise ValueError('in-flight/unknown chunk requires review')
        if chunk['status'] == 'failed' and chunk.get('error_type') not in safe_model_errors:
            reviewed_discard = (chunk.get('error_type') == 'ValueError'
                                and 'ValueError' in reviewed_rejections
                                and 'output' not in chunk and 'output_sha256' not in chunk)
            if not reviewed_discard:
                raise ValueError('non-model extraction/validation failure requires review')
    if state['status'] == 'partial':
        if state.get('written_rows', 0) <= 0:
            raise ValueError('partial without rows requires review')
        return 'partial'
    if state.get('written_rows') != 0 or state.get('accepted_facts') != 0:
        raise ValueError('failed paper with accepted facts/writer effects requires review')
    return 'safe_empty_failure'


def prefix_checkpoint(papers, start_index, folder, sources=None):
    """Audit prior attempts, but compare only latest durable checkpoint to current lake."""
    latest = None
    for info in papers[:start_index - 1]:
        path = Path(folder) / ('local-' + info['id'] + '.json')
        if not path.is_file():
            raise ValueError('prefix gap; choose first never-attempted manifest index')
        state = json.loads(path.read_text())
        reviewed_errors = ()
        receipt = None
        receipt_path = Path(folder) / 'prefix-reviewed-rejections.json'
        if receipt_path.exists():
            receipts = json.loads(receipt_path.read_text())
            if receipts.get('schema_version') != 1:
                raise ValueError('unsupported prefix review schema')
            receipt = receipts.get('papers', {}).get(info['id'])
            if receipt is not None:
                summary_path = Path(folder) / ('local-' + info['id'] + '-summary.json')
                if (receipt.get('state_sha256') != digest(path)
                        or receipt.get('summary_sha256') != digest(summary_path)
                        or receipt.get('pdf_sha256') != info.get('sha256')
                        or receipt.get('checkpoint') != state.get('checkpoint')
                        or receipt.get('allowed_discarded_errors') not in ([], ['ValueError'])):
                    raise ValueError('prior rejection review no longer matches exact artifacts')
                reviewed_errors = tuple(receipt['allowed_discarded_errors'])
        continuation_gate(state, reviewed_rejections=reviewed_errors)
        if sources is not None:
            summary_path = Path(folder) / ('local-' + info['id'] + '-summary.json')
            summary = json.loads(summary_path.read_text())
            original_sources = {k: v for k, v in sources.items() if k != 'suffix_runner'}
            prior_sources = summary.get('source_hashes', {})
            reviewed_prior_version = (receipt is not None
                and receipt.get('prior_suffix_runner_sha256') == prior_sources.get('suffix_runner')
                and bool(receipt.get('prior_suffix_runner_sha256'))
                and {k: v for k, v in prior_sources.items() if k != 'suffix_runner'} == original_sources)
            if ((prior_sources not in (sources, original_sources) and not reviewed_prior_version)
                    or state.get('paper_sha256') != info['sha256']
                    or not isinstance(state.get('fingerprint'), str) or not state['fingerprint']):
                raise ValueError('prior attempt source/PDF identity needs review')
        if not isinstance(state.get('checkpoint'), str) or not state['checkpoint']:
            raise ValueError('missing external checkpoint requires review')
        latest = state['checkpoint']
    return latest


def run_suffix(selected, attempt, audit):
    """A safe failed paper remains failed; only unattempted later IDs advance."""
    failed = False
    for info in selected:
        result, state = attempt(info)
        decision = continuation_gate(state)
        if result.get('status') != state['status']:
            raise ValueError('summary/state conflict')
        failed = failed or decision == 'safe_empty_failure'
        audit({'paper_id': info['id'], **result, 'continuation': decision,
               'complete': False, 'attempted': True})
    return 2 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--start-index', type=int, required=True, help='1-based first NEVER-attempted manifest position')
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
        if type(args.start_index) is not int or not 1 <= args.start_index <= 30 or not 1 <= args.timeout_seconds <= 900:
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
        sources['local_runner'] = digest(SETUP / 'run_local_library.py')
        sources['suffix_runner'] = digest(__file__)
        audit_hashes = {name: digest(build / name if name == 'papers-manifest.json' else SETUP / name)
                        for name in ('papers-manifest.json', 'verification.json', 'download-report.json')}
        config_sha256 = digest(build / 'kdb.toml')
        identity_resolver_sha256 = digest(SETUP / 'recover_local_paper_title.py')
        review_path = build / 'prefix-reviewed-rejections.json'
        review_sha256 = digest(review_path) if review_path.exists() else None
        fp = fingerprint({'mode': 'never-attempted-suffix-v1', 'start_index': args.start_index,
                          'prefix_review_sha256': review_sha256,
                          'identity_resolver_sha256': identity_resolver_sha256,
                          'config_sha256': config_sha256, 'audit_hashes': audit_hashes, 'config': raw, 'sources': sources, 'deadline': args.timeout_seconds,
                          'request_output': 4096, 'request_limit': 20, 'page_timeout': 90})
        def immutable_guard():
            current = source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py'),
                                         'suffix_runner': digest(__file__)}
            if (current != sources or digest(build / 'kdb.toml') != config_sha256
                    or (digest(review_path) if review_path.exists() else None) != review_sha256
                    or digest(SETUP / 'recover_local_paper_title.py') != identity_resolver_sha256
                    or tomllib.loads((build / 'kdb.toml').read_text()) != raw):
                raise ValueError('source/config changed')
            for name, sha in audit_hashes.items():
                if digest(build / name if name == 'papers-manifest.json' else SETUP / name) != sha:
                    raise ValueError('immutable provenance changed')
        selected = select_suffix(papers, args.start_index, build)
        expected_checkpoint = prefix_checkpoint(papers, args.start_index, build, sources)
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
            # Recheck AFTER ownership, before any lake connection or inference.
            selected = select_suffix(papers, args.start_index, build)
            if prefix_checkpoint(papers, args.start_index, build, sources) != expected_checkpoint:
                raise ValueError('prefix changed before lock acquisition')
            immutable_guard()
            ctx = open_context(build / 'kdb.toml', build / 'kdb', model=raw['model'])
            try:
                if expected_checkpoint is not None and data_checkpoint(ctx, build) != expected_checkpoint:
                    raise ValueError('latest prior external lake/bundle checkpoint changed')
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
                    def attempt(info):
                        nonlocal expected_checkpoint
                        select_suffix([info], 1, build)
                        immutable_guard()
                        if expected_checkpoint is not None and data_checkpoint(ctx, build) != expected_checkpoint:
                            raise ValueError('external checkpoint changed between attempts')
                        usage = RunUsage()
                        def resolve_title(paper, seconds):
                            from recover_local_paper_title import resolve_identity
                            immutable_guard()
                            return resolve_identity(paper.pdf, model, context=raw['context'],
                                                    usage=usage, timeout_seconds=min(45, seconds))
                        def extract_page(paper, page, seconds):
                            immutable_guard()
                            if digest(paper.pdf) != info['sha256']:
                                raise ValueError('PDF changed')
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
                            result = process_paper(ctx, info, build, extract_page, resume=False,
                                run_fingerprint=fp, timeout_seconds=args.timeout_seconds,
                                checkpoint=lambda: data_checkpoint(ctx, build), title_resolver=resolve_title)
                        immutable_guard()
                        result['identity_resolver_sha256'] = identity_resolver_sha256
                        result['telemetry'] = dict(telemetry)
                        result['source_hashes'] = sources
                        state = json.loads((build / ('local-' + info['id'] + '.json')).read_text())
                        if state.get('checkpoint') != data_checkpoint(ctx, build):
                            raise ValueError('post-paper external checkpoint changed')
                        expected_checkpoint = state['checkpoint']
                        return result, state
                    def audit(record):
                        atomic_json(build / ('local-' + record['paper_id'] + '-summary.json'), record)
                        emit(record)
                    return run_suffix(selected, attempt, audit)
                finally:
                    logging.disable(previous_logging)
            finally:
                ctx.lake.close()
    except Exception as exc:
        emit({'status': 'blocked_or_failed', **safe_error(exc)})
        return 2


if __name__ == '__main__':
    raise SystemExit(main())