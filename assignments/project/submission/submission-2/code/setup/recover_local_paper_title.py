"""One source-ID title recovery; original native checkpoints and writer only.

This helper is intentionally not the original runner and does not claim complete
coverage. Any interrupted writing state remains blocked for operator review.
"""
from pathlib import Path
import contextlib
import copy
import json
import logging
import os
import sys
import time
import tomllib
import uuid

SETUP = Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP))
import run_local_library as original
from run_free_library import digest, fingerprint, atomic_json, source_hashes, lake_counts, data_checkpoint, safe_error


def choose_heading(headings, selected_id):
    if type(selected_id) is not int or selected_id == 0 or selected_id not in {h['id'] for h in headings}:
        raise ValueError('title refusal or unavailable ID')
    if len([h for h in headings if h['id'] == selected_id]) != 1:
        raise ValueError('ambiguous candidate ID')
    return next(h for h in headings if h['id'] == selected_id)


def guard_state(state, fp, checkpoint, pdf_hash, pages):
    if (state.get('status') != 'failed' or state.get('fingerprint') != fp
            or state.get('checkpoint') != checkpoint or state.get('paper_sha256') != pdf_hash
            or state.get('recovery') or set(state['chunks']) != {str(i) for i in range(1, pages + 1)}
            or any(c['status'] not in ('validated', 'failed', 'deferred') for c in state['chunks'].values())):
        raise ValueError('state/fingerprint/checkpoint/bounds/inflight guard failed')


def reuse_cache(paper, chunks):
    from kdbagent import ingest
    from kdb_tools.validate import normalize_name
    facts = []
    for key, chunk in chunks.items():
        if chunk['status'] == 'running':
            raise ValueError('inflight cache')
        if chunk['status'] != 'validated':
            continue
        if fingerprint(chunk['output']) != chunk['output_sha256']:
            raise ValueError('native payload checksum mismatch')
        out = ingest.ChunkFacts.model_validate(chunk['output'])
        original.validate_output(paper, [int(key)], out)
        if out.paper and (normalize_name(out.paper.title) != normalize_name(paper.title)
                or out.paper.arxiv_id != paper.identity or out.paper.version != paper.version):
            raise ValueError('cached identity conflicts with independently selected title')
        facts.extend(out.facts)
    return facts


def discover_title_sources(pdf):
    """Prospective literal sources: first 12 upright lines in top 40%, 1..3 adjacent lines.

    Every component is independently unique under the unchanged supplied locator.
    A composed title is not presented as a fabricated single quote. At most 34
    sources (33 adjacent combinations plus one original font-layout heading).
    """
    import pdfplumber
    from kdb_tools.locate import find_quote
    from kdbagent.ingest_candidates import candidates
    existing, _, _ = candidates(pdf, 1)
    sources, seen = [], set()
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[0]
        chars = [c for c in page.chars if c.get('upright', True) and c['top'] < page.height * .4]
        words = pdfplumber.utils.extract_words(chars, x_tolerance=3, y_tolerance=3)
        groups = []
        for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
            match = next((g for g in groups if abs(g['top'] - word['top']) <= 3), None)
            if match is None:
                match = {'top': word['top'], 'words': []}; groups.append(match)
            match['words'].append(word)
        lines = []
        # Do not skip an unlocatable line and accidentally join nonadjacent lines.
        for group in sorted(groups, key=lambda g: g['top'])[:12]:
            literal = ' '.join(w['text'] for w in sorted(group['words'], key=lambda w: w['x0']))
            hits = find_quote(page, literal) if literal else []
            lines.append({'top': group['top'], 'part': {'quote': literal, 'page': 1, 'bbox': hits[0]} if len(hits) == 1 else None})
        for start in range(len(lines)):
            for width in (1, 2, 3):
                selected = lines[start:start + width]
                if len(selected) != width or any(x['part'] is None for x in selected):
                    continue
                if any(b['top'] - a['top'] > 40 for a, b in zip(selected, selected[1:])):
                    continue
                title = ' '.join(x['part']['quote'] for x in selected)
                if not title or len(title) > 400 or title in seen:
                    continue
                seen.add(title)
                sources.append({'id': len(sources) + 1, 'title': title,
                                'parts': [x['part'] for x in selected]})
        for heading in existing[:1]:
            if heading['quote'] not in seen:
                sources.append({'id': len(sources) + 1, 'title': heading['quote'],
                    'parts': [{k: heading[k] for k in ('quote', 'page', 'bbox')}]})
    return sources


def identity_from_source(source, identifier, version, header, header_box):
    from kdbagent import ingest
    parts = source['parts']
    if not parts or source['title'] != ' '.join(p['quote'] for p in parts):
        raise ValueError('source composition changed')
    return ingest.PaperIdentity(title=source['title'], arxiv_id=identifier, version=version,
        **parts[0], support=[ingest.Evidence(**p) for p in parts[1:]] +
        [ingest.Evidence(quote=header, page=1, bbox=header_box)])


def resolve_identity(pdf, model, *, context=32768, usage=None, timeout_seconds=45):
    """No lake/file writes or hidden client. One supplied-model native request.

    Returns strict PaperIdentity. Uses the caller's RunUsage when supplied;
    the caller must reserve one request and subtract this time from its deadline.
    The latest response is retained on resolve_identity.last_response for the
    serialized recovery owner's private provenance publication only.
    """
    from kdbagent import ingest
    from kdbagent.ingest_candidates import candidates, header_identity, validate_candidates, TitleChoice
    from kdbagent.ingest_budget import RequestBudget
    from kdb_tools.agent import Chunk
    from kdb_tools.locate import find_quote
    from pydantic_ai import Agent, NativeOutput
    from pydantic_ai.usage import RunUsage, UsageLimits
    import pdfplumber
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 45:
        raise ValueError('identity timeout must be within 45 seconds')
    ingest._validate_options(context, request_output_tokens=128, cumulative_output_tokens=128)
    pdf = Path(pdf)
    initial_hash = digest(pdf)
    identifier, version, header = header_identity(pdf)
    headings = discover_title_sources(pdf)
    if not headings:
        raise ValueError('no uniquely located title candidates')
    with pdfplumber.open(pdf) as doc:
        boxes = find_quote(doc.pages[0], header)
    if len(boxes) != 1:
        raise ValueError('ambiguous header evidence')
    usage = RunUsage() if usage is None else usage
    before_requests = usage.requests
    agent = Agent(model, output_type=NativeOutput(TitleChoice), deps_type=Chunk, retries=0,
        model_settings={'temperature': 0, 'max_tokens': 128, 'timeout': timeout_seconds, 'openai_reasoning_effort': 'none'})
    deps = Chunk(pdf, [1]); deps.ingest_context = context
    prompt = 'TITLE_SELECTION: Select the complete printed article title; 0 rejects all.\nSOURCES:\n' + json.dumps(headings)
    response = agent.run_sync(prompt, deps=deps, usage=usage,
        usage_limits=UsageLimits(request_limit=before_requests + 1, tool_calls_limit=0,
                                  output_tokens_limit=usage.output_tokens + 128),
        capabilities=[RequestBudget()], timeout=timeout_seconds)
    resolve_identity.last_response = {'output': response.output.model_dump(),
        'messages': json.loads(response.all_messages_json()),
        'usage': {'requests': usage.requests, 'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens},
        'headings': headings, 'prompt': prompt}
    heading = choose_heading(headings, response.output.selected_id)
    identity = identity_from_source(heading, identifier, version, header, boxes[0])
    paper = validate_candidates(pdf, identity, facts=[])
    original.validate_output(paper, [1], ingest.ChunkFacts(paper=identity, facts=[]))
    if digest(pdf) != initial_hash:
        raise ValueError('source changed during identity selection')
    return identity


def main():
    from kdbagent import ingest
    from kdbagent.lake import open_context, lake_config
    from kdbagent.ingest_candidates import candidates, header_identity, validate_candidates, TitleChoice
    from kdbagent.ingest_evidence import ensure_paper_mapping
    from kdbagent.ingest_budget import RequestBudget
    from kdb_tools.agent import Chunk
    from kdb_tools.locate import find_quote
    from kdb_tools.validate import validate
    from kdb_tools.ground import ground
    from pypdf import PdfReader
    import pdfplumber
    import httpx2 as httpx
    from openai import AsyncOpenAI
    from pydantic_ai import Agent, NativeOutput
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.usage import RunUsage, UsageLimits
    build = SETUP / 'local-library-20261206'
    report = build / ('title-recovery-' + uuid.uuid4().hex)
    report.mkdir()
    result = {'status': 'blocked', 'complete': False, 'model_requests': 0}
    ctx = None
    started = time.monotonic()
    with original.exclusive(build):
        try:
            raw = tomllib.loads((build / 'kdb.toml').read_text())
            original.check_config(raw)
            manifest = json.loads((build / 'papers-manifest.json').read_text())
            if len(manifest) != 30 or manifest[1]['version'] != '2212.06817v2':
                raise ValueError('exact manifest index 2 required')
            info = dict(manifest[1], id='2212.06817', pages=31)
            original.check_paper(info)
            verification = {p['version']: p for p in json.loads((SETUP / 'verification.json').read_text())['papers']}
            downloads = {p['version']: p for p in json.loads((SETUP / 'download-report.json').read_text()) if p.get('ok') is True}
            pdf = build / 'kdb/papers/2212.06817.pdf'
            source = downloads[info['version']]
            if (Path(info['path']).resolve() != pdf.resolve() or digest(pdf) != info['sha256']
                    or verification[info['version']]['sha256'] != info['sha256']
                    or verification[info['version']]['pages'] != 31
                    or source['sha256'] != info['sha256'] or source.get('held_out') is not False
                    or source['url'] != 'https://arxiv.org/pdf/' + info['version']
                    or info['origin'] not in ('https://arxiv.org/pdf/' + info['version'], 'https://arxiv.org/abs/' + info['version'])
                    or len(PdfReader(pdf).pages) != 31):
                raise ValueError('manifest/source/PDF provenance mismatch')
            lc = lake_config(build / 'kdb.toml')
            if any(not Path(p).resolve().is_relative_to(build.resolve()) for p in (lc.catalog, lc.data_path)):
                raise ValueError('lake escapes build')
            state_path = build / 'local-2212.06817.json'
            summary_path = build / 'local-2212.06817-summary.json'
            state_bytes, summary_bytes = state_path.read_bytes(), summary_path.read_bytes()
            state, summary = json.loads(state_bytes), json.loads(summary_bytes)
            (report / 'original-state.opaque.json').write_bytes(state_bytes)
            (report / 'original-summary.opaque.json').write_bytes(summary_bytes)
            sources = source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py')}
            if sources != summary['source_hashes']:
                raise ValueError('original source closure changed')
            run_fp = fingerprint({'config': raw, 'sources': sources, 'deadline': 900,
                                  'request_output': 4096, 'request_limit': 20, 'page_timeout': 90})
            fp = fingerprint({'run': run_fp, 'paper': info})
            ctx = open_context(build / 'kdb.toml', build / 'kdb', model=raw['model'])
            cp = data_checkpoint(ctx, build)
            guard_state(state, fp, cp, info['sha256'], 31)
            if state.get('written_rows') != 0 or state.get('complete') is not False:
                raise ValueError('only unwritten failed partial target eligible')
            if header_identity(pdf)[:2] != (info['id'], 'v2'):
                raise ValueError('strict independent header identity/version mismatch')
            if str((PdfReader(pdf).metadata or {}).get('/Title') or '').strip():
                raise ValueError('recovery requires absent metadata title')
            ensure_paper_mapping(ctx, info['id'], info['sha256'], 'v2')
            before_counts = lake_counts(ctx)
            if ctx.lake.con.execute('SELECT count(*) FROM papers WHERE arxiv_id = ?', [info['id']]).fetchone()[0]:
                raise ValueError('target already written')
            headings = discover_title_sources(pdf)
            if not headings:
                raise ValueError('no uniquely located title candidates')
            identifier, version, header = header_identity(pdf)
            with pdfplumber.open(pdf) as doc:
                boxes = find_quote(doc.pages[0], header)
            if len(boxes) != 1:
                raise ValueError('header quote location is ambiguous')
            provenance = {'schema_version': 1, 'kind': 'separate_local_title_selection_native_cache_recovery',
                'recovery_code_sha256': digest(__file__), 'original_sources_sha256': fingerprint(sources),
                'original_state_sha256': digest(report / 'original-state.opaque.json'),
                'original_summary_sha256': digest(report / 'original-summary.opaque.json'),
                'original_fingerprint': fp, 'original_checkpoint': cp, 'config_sha256': digest(build / 'kdb.toml'),
                'manifest_sha256': digest(build / 'papers-manifest.json'), 'paper_sha256': info['sha256'],
                'model': raw['model'], 'base_url': raw['base_url'], 'request_limit': 1,
                'output_tokens_limit': 128, 'timeout_seconds': 45, 'retries': 0, 'allowed_pages': [1],
                'artifact_directory': str(report.relative_to(build)), 'origin': info['origin']}
            atomic_json(report / 'provenance.json', provenance)
            with httpx.Client(trust_env=False, timeout=5, follow_redirects=False) as probe:
                running = probe.get('http://127.0.0.1:11434/api/ps'); running.raise_for_status()
                if raw['model'] not in [m['name'] for m in running.json()['models']]:
                    raise ValueError('configured local model is not loaded')
            client = AsyncOpenAI(api_key='local', base_url=raw['base_url'], max_retries=0, timeout=45,
                http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=45))
            model = OpenAIChatModel(raw['model'], provider=OllamaProvider(openai_client=client))
            usage = RunUsage()
            identity = resolve_identity(pdf, model, context=raw['context'], usage=usage, timeout_seconds=45)
            result['model_requests'] = usage.requests
            atomic_json(report / 'title-response.json', resolve_identity.last_response)
            paper = validate_candidates(pdf, identity, facts=[])
            atomic_json(report / 'validated-identity.json', identity.model_dump(mode='json'))
            provenance.update(identity_response_sha256=digest(report / 'title-response.json'),
                identity_artifact_sha256=digest(report / 'validated-identity.json'),
                usage={'requests': usage.requests, 'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens})
            facts = reuse_cache(paper, state['chunks'])
            kept, rejected = original.valid_subset(ctx, paper, facts)
            if not kept:
                raise ValueError('no original-writer-eligible facts')
            # Recheck every external mutable boundary immediately before first write.
            if (source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py')} != sources
                    or tomllib.loads((build / 'kdb.toml').read_text()) != raw
                    or digest(pdf) != info['sha256'] or data_checkpoint(ctx, build) != cp
                    or state_path.read_bytes() != state_bytes or summary_path.read_bytes() != summary_bytes
                    or digest(__file__) != provenance['recovery_code_sha256']
                    or digest(build / 'papers-manifest.json') != provenance['manifest_sha256']):
                raise ValueError('prewrite immutable boundary changed')
            atomic_json(report / 'provenance.json', provenance)
            state['recovery'] = provenance
            state['status'] = 'writing'
            atomic_json(state_path, state)
            rows = ingest.write_rows(ctx, paper, kept)
            check = ingest.check(ctx, rows)
            validation = validate(ctx.root, lake=ctx.lake)
            grounding = ground(ctx.root, lake=ctx.lake, store=ctx.store)
            if not rows or check.errors or validation.errors or grounding.errors:
                raise ValueError('writer or supplied checks failed; writing remains blocked')
            counts = lake_counts(ctx)
            ctx.lake.close(); ctx = None
            ctx = open_context(build / 'kdb.toml', build / 'kdb', model=raw['model'])
            reopened_counts = lake_counts(ctx)
            check = ingest.check(ctx, rows)
            validation = validate(ctx.root, lake=ctx.lake)
            grounding = ground(ctx.root, lake=ctx.lake, store=ctx.store)
            target = ctx.lake.con.execute('SELECT title, arxiv_id, version, media FROM papers WHERE arxiv_id = ?', [info['id']]).fetchall()
            if (counts != reopened_counts or len(target) != 1
                    or tuple(target[0]) != (paper.title, paper.identity, paper.version, paper.sha256)
                    or check.errors or validation.errors or grounding.errors or digest(pdf) != info['sha256']):
                raise ValueError('independent reopen verification failed')
            if source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py')} != sources:
                raise ValueError('source closure changed during write')
            state.update(status='partial', complete=False, coverage_review_complete=False,
                semantic_review_pending=True, accepted_facts=len(kept), extracted_facts=len(facts),
                reject_audit=rejected, original_reject_audit=copy.deepcopy(json.loads(state_bytes)['reject_audit']),
                written_rows=len(rows), counts=reopened_counts, checkpoint=data_checkpoint(ctx, build),
                validation={'errors': validation.errors, 'warnings': validation.warnings},
                grounding={'errors': grounding.errors, 'warnings': grounding.warnings}, check_errors=len(check.errors))
            # Chunk objects are immutable originals: no identity insertion or page promotion.
            if fingerprint(state['chunks']) != fingerprint(json.loads(state_bytes)['chunks']):
                raise ValueError('native checkpoint mutation')
            result.update({k: state[k] for k in ('status', 'complete', 'accepted_facts', 'extracted_facts',
                'written_rows', 'counts', 'validation', 'grounding', 'check_errors')})
            result.update(validated_pages=sum(c['status']=='validated' for c in state['chunks'].values()),
                failed_pages=sum(c['status']=='failed' for c in state['chunks'].values()),
                deferred_pages=sum(c['status']=='deferred' for c in state['chunks'].values()),
                rejected_facts=len(rejected), total_pages=31, independent_reopen_verified=True,
                before_counts=before_counts, recovery_elapsed_seconds=round(time.monotonic()-started, 3))
            atomic_json(state_path, state)
            new_summary = {**summary, **result, 'source_hashes': sources, 'recovery': provenance}
            atomic_json(summary_path, new_summary)
            if json.loads(state_path.read_text()) != state or json.loads(summary_path.read_text()) != new_summary:
                raise ValueError('publication readback failed')
            atomic_json(report / 'counts.json', result)
            atomic_json(build / 'title-recovery-counts.json', result)
            print(json.dumps(result), flush=True)
            return 0
        except BaseException as exc:
            import traceback
            result['error_locations'] = [{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                                         for f in traceback.extract_tb(exc.__traceback__)]
            result.update(safe_error(exc))
            atomic_json(report / 'counts.json', result)
            atomic_json(build / 'title-recovery-counts.json', result)
            print(json.dumps(result), flush=True)
            return 2
        finally:
            if ctx is not None:
                ctx.lake.close()


if __name__ == '__main__':
    logging.disable(logging.CRITICAL)
    output = sys.stdout
    with open(os.devnull, 'w') as sink, contextlib.redirect_stderr(sink):
        # Writers can emit quotes; only the explicitly sanitized result is public.
        import io
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            exit_code = main()
        lines = captured.getvalue().splitlines()
        if lines:
            print(lines[-1], file=output, flush=True)
    raise SystemExit(exit_code)
