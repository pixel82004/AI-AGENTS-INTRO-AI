"""Audited first-ten recovery. No prefix replay, no target beyond manifest index ten.
All PDF/cache handling stays inside this program; public output is metadata only.
"""
from pathlib import Path
import argparse
import contextlib
import copy
import io
import json
import logging
import os
import sys
import time
import tomllib
import traceback

SETUP = Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP))
sys.path.insert(0, str(SETUP.parent / 'agent'))
import run_local_remaining as runner
from run_free_library import digest, fingerprint, atomic_json, source_hashes, lake_counts, data_checkpoint
BUILD = SETUP / 'local-library-20261206'
BASELINE = SETUP / 'first-ten-recovery-baseline'
SUFFIX_SHA = 'a21b01b1b659dc3bdb865994c416fda2e8abae3585c5648b0815b336b4933d41'


def diagnose(exc):
    result = {'error_type': type(exc).__name__, 'frames': [
        {'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
        for f in traceback.extract_tb(exc.__traceback__)]}
    chain = []
    seen = set()
    current = exc.__cause__ or exc.__context__
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append({'error_type': type(current).__name__, 'frames': [
            {'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
            for f in traceback.extract_tb(current.__traceback__)]})
        current = current.__cause__ or current.__context__
    result['chain'] = chain
    return result


def cache_view(state, pages):
    if (state.get('status') != 'failed' or state.get('complete') is not False
            or any(k in state for k in ('accepted_facts', 'written_rows', 'recovery'))):
        raise ValueError('not an unwritten interrupted failed state')
    chunks = copy.deepcopy(state['chunks'])
    if any(not str(k).isdigit() or not 1 <= int(k) <= pages for k in chunks):
        raise ValueError('invalid page bounds')
    for page in range(1, pages + 1):
        c = chunks.get(str(page))
        if c is None or c['status'] == 'running':
            chunks[str(page)] = {'status': 'deferred', 'reason': 'No validated output after original fatal interruption'}
        elif c['status'] not in ('validated', 'failed', 'deferred'):
            raise ValueError('unknown chunk state')
    return chunks


def select_ten(papers):
    if len(papers) != 30:
        raise ValueError('exact manifest required')
    return [papers[9]]


def transition_guard(old, new, approved_prepare_sha256):
    """Permit exactly one explicitly approved AGENT transition; never refresh old hashes."""
    key = str(Path('kdbagent') / 'ingest_prompt.py')
    changed = sorted(k for k in set(old['sources']) | set(new['sources'])
                     if old['sources'].get(k) != new['sources'].get(k))
    if (changed != [key] or new['sources'].get(key) != approved_prepare_sha256
            or not approved_prepare_sha256
            or {k:v for k,v in old.items() if k not in ('sources','helper')} !=
               {k:v for k,v in new.items() if k not in ('sources','helper')}):
        raise ValueError('unreviewed source/config transition')
    return changed


def setup_context():
    from kdbagent.lake import lake_config
    raw = tomllib.loads((BUILD / 'kdb.toml').read_text())
    runner.check_config(raw)
    if digest(SETUP / 'run_local_remaining.py') != SUFFIX_SHA:
        raise ValueError('unreviewed runner version')
    audits = {n: digest(BUILD / n if n == 'papers-manifest.json' else SETUP / n)
              for n in ('papers-manifest.json', 'verification.json', 'download-report.json')}
    sources = source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py'),
                                'suffix_runner': digest(SETUP / 'run_local_remaining.py')}
    verification = {p['version']: p for p in json.loads((SETUP / 'verification.json').read_text())['papers']}
    downloads = {p['version']: p for p in json.loads((SETUP / 'download-report.json').read_text()) if p.get('ok') is True}
    manifest = json.loads((BUILD / 'papers-manifest.json').read_text())
    papers = []
    for item in manifest:
        v = verification[item['version']]
        ident = item['version'].rsplit('v', 1)[0]
        p = dict(item, id=ident, pages=v['pages'])
        runner.check_paper(p)
        d = downloads[p['version']]
        if (p['sha256'] != v['sha256'] or p['sha256'] != d['sha256']
                or d.get('held_out') is not False or d['url'] != 'https://arxiv.org/pdf/' + p['version']
                or p['origin'] not in ('https://arxiv.org/pdf/' + p['version'], 'https://arxiv.org/abs/' + p['version'])
                or Path(p['path']).resolve() != (BUILD / 'kdb/papers' / (ident + '.pdf')).resolve()
                or digest(p['path']) != p['sha256']):
            raise ValueError('immutable original PDF provenance failed')
        papers.append(p)
    if len(papers) != 30 or len({p['id'] for p in papers}) != 30:
        raise ValueError('invalid corpus manifest')
    if papers[8]['version'] != '2411.19650v1' or papers[9]['version'] != '2403.12945v2':
        raise ValueError('target identity mismatch')
    lc = lake_config(BUILD / 'kdb.toml')
    if any(not Path(p).resolve().is_relative_to(BUILD) for p in (lc.catalog, lc.data_path)):
        raise ValueError('lake escapes isolated build')
    closure = {'sources': sources, 'audits': audits, 'config': digest(BUILD / 'kdb.toml'),
               'resolver': digest(SETUP / 'recover_local_paper_title.py'),
               'review': digest(BUILD / 'prefix-reviewed-rejections.json'), 'helper': digest(__file__)}
    def guard():
        now = source_hashes() | {'local_runner': digest(SETUP / 'run_local_library.py'),
                                'suffix_runner': digest(SETUP / 'run_local_remaining.py')}
        if (now != sources or digest(BUILD / 'kdb.toml') != closure['config']
                or digest(SETUP / 'recover_local_paper_title.py') != closure['resolver']
                or digest(BUILD / 'prefix-reviewed-rejections.json') != closure['review']
                or digest(__file__) != closure['helper']):
            raise ValueError('runtime source/config closure changed')
        for n, sha in audits.items():
            if digest(BUILD / n if n == 'papers-manifest.json' else SETUP / n) != sha:
                raise ValueError('audit closure changed')
    return raw, papers, closure, guard


def original_fp(raw, info, closure):
    fp = fingerprint({'mode': 'never-attempted-suffix-v1', 'start_index': 4,
        'prefix_review_sha256': closure['review'], 'identity_resolver_sha256': closure['resolver'],
        'config_sha256': closure['config'], 'audit_hashes': closure['audits'], 'config': raw,
        'sources': closure['sources'], 'deadline': 900, 'request_output': 4096,
        'request_limit': 20, 'page_timeout': 90})
    return fingerprint({'run': fp, 'paper': info})


def checks(ctx, rows):
    from kdbagent import ingest
    from kdb_tools.validate import validate
    from kdb_tools.ground import ground
    c = ingest.check(ctx, rows)
    v = validate(ctx.root, lake=ctx.lake)
    g = ground(ctx.root, lake=ctx.lake, store=ctx.store)
    result = {'check_errors': len(c.errors), 'validation': {'errors': v.errors, 'warnings': v.warnings},
              'grounding': {'errors': g.errors, 'warnings': g.warnings}}
    if c.errors or v.errors or g.errors:
        raise ValueError('supplied checks failed')
    return result


def recover_nine(raw, papers, closure, guard):
    from kdbagent import ingest
    from kdbagent.lake import open_context
    from kdbagent.ingest_candidates import validate_candidates
    from kdb_tools.validate import normalize_name
    info = papers[8]
    path = BUILD / 'local-2411.19650.json'
    original_bytes = path.read_bytes()
    if original_bytes != (BASELINE / path.name).read_bytes():
        raise ValueError('original state changed since preservation')
    state = json.loads(original_bytes)
    view = cache_view(state, info['pages'])
    if state['fingerprint'] != original_fp(raw, info, closure):
        raise ValueError('original runtime fingerprint mismatch')
    if ([k for k,c in state['chunks'].items() if c['status'] == 'validated'] != ['1','2']
            or [k for k,c in state['chunks'].items() if c['status'] == 'running'] != ['4']):
        raise ValueError('observed interrupted pattern changed')
    with runner.exclusive(BUILD):
        ctx = open_context(BUILD / 'kdb.toml', BUILD / 'kdb', model=raw['model'])
        try:
            if data_checkpoint(ctx, BUILD) != state['checkpoint']:
                raise ValueError('original lake checkpoint changed')
            before = lake_counts(ctx)
            if ctx.lake.con.execute('SELECT count(*) FROM papers WHERE arxiv_id=?',[info['id']]).fetchone()[0]:
                raise ValueError('unexpected prior writer effects')
            identity = ingest.PaperIdentity.model_validate(state['identity_resolution'])
            paper = validate_candidates(Path(info['path']), identity, facts=[])
            runner.validate_output(paper, [1], ingest.ChunkFacts(paper=identity, facts=[]))
            if paper.identity != info['id'] or paper.version != 'v1':
                raise ValueError('validated identity mismatch')
            facts = []
            hashes = {}
            for key, chunk in state['chunks'].items():
                if chunk['status'] != 'validated': continue
                if fingerprint(chunk['output']) != chunk['output_sha256']:
                    raise ValueError('cached response checksum mismatch')
                out = ingest.ChunkFacts.model_validate(chunk['output'])
                runner.validate_output(paper, [int(key)], out)
                if out.paper and (normalize_name(out.paper.title) != normalize_name(paper.title)
                                  or out.paper.arxiv_id != paper.identity or out.paper.version != paper.version):
                    raise ValueError('cached title/header conflict')
                hashes[key] = chunk['output_sha256']
                facts.extend(out.facts)
            kept, rejected = runner.valid_subset(ctx, paper, facts)
            if not kept or not paper.title: raise ValueError('no eligible cached records/title')
            guard()
            if path.read_bytes() != original_bytes or data_checkpoint(ctx, BUILD) != state['checkpoint']:
                raise ValueError('prewrite state/checkpoint changed')
            provenance = {'mode': 'explicit-first-ten-original-cache-recovery-v1', 'closure': closure,
                'original_state_sha256': digest(BASELINE / path.name), 'original_fingerprint': state['fingerprint'],
                'original_checkpoint': state['checkpoint'], 'original_response_checksums': hashes,
                'identity_sha256': fingerprint(state['identity_resolution']), 'model_requests': 0,
                'failed_or_unattempted_outputs_promoted': False}
            state.update(status='writing', recovery=provenance)
            atomic_json(path, state)
            rows = ingest.write_rows(ctx, paper, kept)
            first_checks = checks(ctx, rows)
            counts = lake_counts(ctx)
            ctx.lake.close(); ctx = None
            ctx = open_context(BUILD / 'kdb.toml', BUILD / 'kdb', model=raw['model'])
            reopened = lake_counts(ctx)
            result_checks = checks(ctx, rows)
            target = ctx.lake.con.execute('SELECT title,arxiv_id,version,media FROM papers WHERE arxiv_id=?',[info['id']]).fetchall()
            if (counts != reopened or len(target) != 1 or tuple(target[0]) != (paper.title,paper.identity,paper.version,paper.sha256)):
                raise ValueError('independent saved/reopened identity/counts mismatch')
            guard()
            if fingerprint(state['chunks']) != fingerprint(json.loads(original_bytes)['chunks']):
                raise ValueError('original chunks changed')
            result = {'paper_id': info['id'], 'status': 'partial', 'complete': False,
                'accepted_facts': len(kept), 'extracted_facts': len(facts), 'rejected_facts': len(rejected),
                'written_rows': len(rows), 'counts': reopened, 'before_counts': before, **result_checks,
                'validated_pages': sum(c['status']=='validated' for c in view.values()),
                'failed_pages': sum(c['status']=='failed' for c in view.values()),
                'deferred_pages': sum(c['status']=='deferred' for c in view.values()), 'total_pages': info['pages'],
                'interrupted_page': 4, 'original_chunks_preserved': True, 'independent_reopen_verified': True,
                'coverage_review_complete': False, 'semantic_review_pending': True, 'model_requests': 0}
            state.update(**{k:v for k,v in result.items() if k not in ('paper_id','before_counts')},
                         reject_audit=rejected, recovery_coverage=view,
                         checkpoint=data_checkpoint(ctx,BUILD))
            # Coverage view retains copies of exact cached payloads, never new output.
            atomic_json(path,state)
            summary = dict(result, source_hashes=closure['sources'], recovery=provenance,
                           checkpoint=state['checkpoint'], fingerprint=state['fingerprint'])
            atomic_json(BUILD/'local-2411.19650-summary.json',summary)
            proof = dict(result, state_sha256=digest(path), summary_sha256=digest(BUILD/'local-2411.19650-summary.json'),
                         checkpoint=state['checkpoint'], provenance=provenance)
            atomic_json(BUILD/'first-ten-recovery-nine.json',proof)
            if json.loads(path.read_text()) != state or json.loads((BUILD/'first-ten-recovery-nine.json').read_text()) != proof:
                raise ValueError('recovery publication readback mismatch')
            return result
        finally:
            if ctx is not None: ctx.lake.close()


def make_model(raw):
    import httpx2 as httpx
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider
    with httpx.Client(trust_env=False,timeout=5,follow_redirects=False) as probe:
        r=probe.get(raw['base_url'][:-3]+'/api/tags');r.raise_for_status()
        if raw['model'] not in [m['name'] for m in r.json()['models']]:
            raise ValueError('configured local model unavailable')
    client=AsyncOpenAI(api_key='local',base_url=raw['base_url'],max_retries=0,timeout=90,
        http_client=httpx.AsyncClient(trust_env=False,follow_redirects=False,timeout=90))
    return OpenAIChatModel(raw['model'],provider=OllamaProvider(openai_client=client))


def extractor_for(ctx, info, raw, model, usage, guard, *, agent=None):
    from kdbagent import ingest
    from kdb_tools.agent import Chunk, pdf_chunks
    from kdbagent.ingest_budget import RequestBudget
    from kdbagent.ingest_prompt import prepare
    from pydantic_ai.usage import UsageLimits
    agent=agent or ingest.make_agent(model,native_output=True,retries=1,
        settings={'temperature':0,'max_tokens':4096,'openai_reasoning_effort':'none'})
    def extract(paper,page,seconds):
        guard()
        if digest(paper.pdf)!=info['sha256']:raise ValueError('immutable PDF changed')
        chunk,text=next((c,p) for c,p in pdf_chunks(paper.pdf,1) if c.pages==[page])
        prompt=prepare(ctx,paper.pdf,[page],text)
        prompt+='\nReturn model/dataset/training/result facts only when fully explicit. '
        prompt+='Unknown trials or unsupported numeric/table conditions must be omitted, never guessed. '
        prompt+='An empty output is partial, never a paper-wide absence claim.'
        deps=Chunk(paper.pdf,[page]);deps.ingest_context=raw['context']
        return agent.run_sync(prompt,deps=deps,usage=usage,
            model_settings={'max_tokens':4096,'timeout':min(75,seconds)},
            usage_limits=UsageLimits(request_limit=20,tool_calls_limit=0,output_tokens_limit=49152),
            capabilities=[RequestBudget()],timeout=seconds).output
    return extract


def diagnose_nine(raw,papers,closure,guard):
    from kdbagent import ingest
    from kdbagent.lake import open_context
    from kdbagent.ingest_candidates import validate_candidates
    from pydantic_ai.usage import RunUsage
    marker=BUILD/'first-ten-nine-diagnostic.json'
    if marker.exists():raise ValueError('bounded replay already attempted')
    with runner.exclusive(BUILD):
        ctx=open_context(BUILD/'kdb.toml',BUILD/'kdb',model=raw['model'])
        try:
            before=data_checkpoint(ctx,BUILD)
            state=json.loads((BASELINE/'local-2411.19650.json').read_text())
            paper=validate_candidates(Path(papers[8]['path']),ingest.PaperIdentity.model_validate(state['identity_resolution']),facts=[])
            usage=RunUsage()
            result={'paper_id':papers[8]['id'],'page':4,'mode':'one-bounded-exact-failed-page-replay',
                    'original_failure_type':'ValueError','original_trace_available':False,'closure':closure,
                    'status':'started','request_limit':20,'page_timeout':90,'request_output':4096}
            atomic_json(marker,result)
            try:
                out=extractor_for(ctx,papers[8],raw,make_model(raw),usage,guard)(paper,4,90)
                runner.validate_output(paper,[4],out)
                result.update(status='replay_validated_not_promoted',facts=len(out.facts),
                              root_cause_category='original_failure_not_reproduced')
            except Exception as exc:
                result.update(status='replay_failed',diagnostic=diagnose(exc),
                              root_cause_category='bounded_replay_failure_not_automatically_original_cause')
            guard()
            if data_checkpoint(ctx,BUILD)!=before:raise ValueError('read-only replay modified lake')
            result.update(model_requests=usage.requests,input_tokens=usage.input_tokens,output_tokens=usage.output_tokens,
                          lake_checkpoint_unchanged=True,outputs_promoted=0)
            atomic_json(marker,result)
            if json.loads(marker.read_text())!=result:raise ValueError('diagnostic readback mismatch')
            return result
        finally:ctx.lake.close()


def run_ten(raw,papers,closure,guard,preflight=False):
    from kdbagent.lake import open_context
    from recover_local_paper_title import resolve_identity
    from pydantic_ai.usage import RunUsage
    selected=select_ten(papers)
    info=selected[0]
    runner.select_suffix(selected,1,BUILD)
    # Preserve old prefix gate for 1..8; explicit hash-bound recovery proof replaces only 9.
    runner.prefix_checkpoint(papers,9,BUILD,closure['sources'])
    proof=json.loads((BUILD/'first-ten-recovery-nine.json').read_text())
    if (proof['state_sha256']!=digest(BUILD/'local-2411.19650.json')
            or proof['summary_sha256']!=digest(BUILD/'local-2411.19650-summary.json')
            or proof['provenance']['closure']!=closure
            or proof.get('independent_reopen_verified') is not True
            or proof['status']!='partial' or proof['check_errors'] or proof['validation']['errors'] or proof['grounding']['errors']):
        raise ValueError('explicit recovery gate failed')
    if preflight:return {'status':'ten_preflight_passed','selected_indexes':[10],'selected_count':1,'verified_pdf_hashes':len(papers),'model_requests':0}
    with runner.exclusive(BUILD):
        ctx=open_context(BUILD/'kdb.toml',BUILD/'kdb',model=raw['model'])
        try:
            if data_checkpoint(ctx,BUILD)!=proof['checkpoint']:raise ValueError('recovery lake checkpoint changed')
            guard(); runner.select_suffix(selected,1,BUILD)
            usage=RunUsage();model=make_model(raw)
            run_fp=fingerprint({'mode':'first-ten-only-never-attempted-v1','selected_indexes':[10],
                'closure':closure,'paper9_proof_sha256':digest(BUILD/'first-ten-recovery-nine.json'),
                'deadline':900,'request_output':4096,'request_limit':20,'page_timeout':90})
            def title(paper,seconds):
                guard()
                return resolve_identity(paper.pdf,model,context=raw['context'],usage=usage,timeout_seconds=min(45,seconds))
            result=runner.process_paper(ctx,info,BUILD,extractor_for(ctx,info,raw,model,usage,guard),
                run_fingerprint=run_fp,timeout_seconds=900,checkpoint=lambda:data_checkpoint(ctx,BUILD),title_resolver=title)
            guard()
            counts=lake_counts(ctx);ctx.lake.close();ctx=None
            ctx=open_context(BUILD/'kdb.toml',BUILD/'kdb',model=raw['model'])
            reopened=lake_counts(ctx); supplied=checks(ctx,[])
            if counts!=reopened:raise ValueError('paper ten reopen counts mismatch')
            state=json.loads((BUILD/('local-'+info['id']+'.json')).read_text())
            runner.continuation_gate(state)
            result.update(paper_id=info['id'],source_hashes=closure['sources'],recovery_helper_closure=closure,
                selected_indexes=[10],independent_reopen_verified=True,model_requests=usage.requests,
                input_tokens=usage.input_tokens,output_tokens=usage.output_tokens,**supplied)
            atomic_json(BUILD/('local-'+info['id']+'-summary.json'),result)
            atomic_json(BUILD/'first-ten-ten-result.json',result)
            if json.loads((BUILD/'first-ten-ten-result.json').read_text())!=result:raise ValueError('ten publication mismatch')
            return result
        finally:
            if ctx is not None:ctx.lake.close()


def review_prior_ten_chunks(chunks):
    safe = {'IngestBudgetError','ModelAPIError','RunTimedOut'}
    if (set(chunks) != set(map(str,range(1,7))) or chunks['6']['status'] != 'running'
            or any(chunks[str(n)]['status'] != 'failed' or chunks[str(n)].get('error_type') not in safe
                   for n in range(1,6))
            or any('output' in c or 'output_sha256' in c for c in chunks.values())):
        raise ValueError('original ten zero-cache failures require explicit review')


def continue_ten(raw, papers, closure, guard, approved_prepare_sha256, preflight=False):
    """Keep first failed attempt immutable; continue only pages 6..26 in a new ledger."""
    from kdbagent import ingest
    from kdbagent.ingest_candidates import validate_candidates
    from kdbagent.ingest_budget import IngestBudgetError
    from kdbagent.lake import open_context
    from kdb_tools.validate import normalize_name
    from pydantic_ai.usage import RunUsage
    info = select_ten(papers)[0]
    oldpath = BUILD / 'local-2403.12945.json'
    original_bytes = oldpath.read_bytes()
    if original_bytes != (BASELINE / ('before-continuation-' + oldpath.name)).read_bytes():
        raise ValueError('original ten state changed after preservation')
    original = json.loads(original_bytes)
    nine_proof = BUILD / 'first-ten-recovery-nine.json'
    proof = json.loads(nine_proof.read_text())
    oldclosure = proof['provenance']['closure']
    changed = transition_guard(oldclosure, closure, approved_prepare_sha256)
    oldhelper = BASELINE / 'before-continuation-recover_first_ten.py'
    if digest(oldhelper) != oldclosure['helper']:
        raise ValueError('prior actual helper bytes do not match original provenance')
    oldrun = fingerprint({'mode':'first-ten-only-never-attempted-v1','selected_indexes':[10],
        'closure':oldclosure,'paper9_proof_sha256':digest(nine_proof),
        'deadline':900,'request_output':4096,'request_limit':20,'page_timeout':90})
    if original['fingerprint'] != fingerprint({'run':oldrun,'paper':info}):
        raise ValueError('original ten source/config/run fingerprint mismatch')
    if (original['status'] != 'failed' or original.get('complete') is not False
            or any(k in original for k in ('accepted_facts','written_rows','recovery'))
            or set(original['chunks']) != set(map(str,range(1,7)))
            or original['chunks']['6']['status'] != 'running'
            or any(original['chunks'][str(n)]['status'] != 'failed' for n in range(1,6))
            or any('output' in c or 'output_sha256' in c for c in original['chunks'].values())):
        raise ValueError('observed zero-cache prewriter interruption differs')
    review_prior_ten_chunks(original['chunks'])
    if (proof['state_sha256'] != digest(BUILD/'local-2411.19650.json')
            or proof['summary_sha256'] != digest(BUILD/'local-2411.19650-summary.json')):
        raise ValueError('paper nine durable proof changed')
    folder = BUILD / 'first-ten-ten-continuation'
    if folder.exists(): raise ValueError('continuation already attempted; review required')
    provenance = {'mode':'explicit-reviewed-prepare-transition-ten-pages6-through26-v1',
        'changed_agent_sources':changed,'original_closure':oldclosure,'current_closure':closure,
        'approved_prepare_sha256':approved_prepare_sha256,'original_state_sha256':digest(oldpath),
        'original_fingerprint':original['fingerprint'],'original_checkpoint':original['checkpoint'],
        'preserved_failed_pages':[1,2,3,4,5],'selected_indexes':[10],'new_page_range':[6,26],
        'original_validated_outputs':0,'original_cached_facts':0,'deadline':900,
        'request_limit':20,'request_output':4096,'page_timeout':90,
        'identity_response_sha256':fingerprint(original['identity_resolution'])}
    if preflight:
        return {'status':'ten_continuation_preflight_passed','selected_indexes':[10],
            'page_range':[6,26],'preserved_failed_pages':5,'validated_original_outputs':0,
            'source_transition_verified':True,'model_requests':0}
    with runner.exclusive(BUILD):
        guard()
        ctx = open_context(BUILD/'kdb.toml',BUILD/'kdb',model=raw['model'])
        try:
            if data_checkpoint(ctx,BUILD) != original['checkpoint']:
                raise ValueError('lake changed after original failed ten attempt')
            before = lake_counts(ctx)
            if before != proof['counts'] or ctx.lake.con.execute('select count(*) from papers where arxiv_id=?',[info['id']]).fetchone()[0]:
                raise ValueError('unexpected prior factual writer effects')
            before_checks = checks(ctx,[])
            identity = ingest.PaperIdentity.model_validate(original['identity_resolution'])
            paper = validate_candidates(Path(info['path']),identity,facts=[])
            runner.validate_output(paper,[1],ingest.ChunkFacts(paper=identity,facts=[]))
            if paper.identity != info['id'] or paper.version != 'v2':
                raise ValueError('original cached identity conflicts')
            folder.mkdir()
            atomic_json(folder/'provenance.json',provenance)
            state = {'schema_version':1,'fingerprint':fingerprint(provenance),
                'paper_sha256':info['sha256'],'status':'extracting','complete':False,
                'chunks':copy.deepcopy(original['chunks']),'identity_resolution':copy.deepcopy(original['identity_resolution']),
                'provenance':provenance,'checkpoint':original['checkpoint'],'attempt':2}
            for page in range(6,info['pages']+1):
                state['chunks'][str(page)] = {'status':'deferred','reason':'Not yet attempted in reviewed continuation'}
            statepath = folder / 'local-2403.12945.json'
            def save():
                state['checkpoint'] = data_checkpoint(ctx,BUILD)
                atomic_json(statepath,state)
            save()
            started=time.monotonic();usage=RunUsage()
            extract=extractor_for(ctx,info,raw,make_model(raw),usage,guard)
            try:
                for page in range(6,info['pages']+1):
                    remaining=900-(time.monotonic()-started)
                    if remaining <= 0: continue
                    state['chunks'][str(page)]={'status':'running','attempt':2};save()
                    try:out=extract(paper,page,min(90,remaining))
                    except IngestBudgetError as exc:
                        state['chunks'][str(page)]={'status':'failed','attempt':2,'error_type':type(exc).__name__}
                    except ValueError:raise
                    except Exception as exc:
                        if type(exc).__name__ not in {'UnexpectedModelBehavior','ModelHTTPError','APITimeoutError',
                                'ModelAPIError','RunTimedOut','APIConnectionError','TimeoutError',
                                'UsageLimitExceeded','RateLimitError','InternalServerError','APIStatusError'}:
                            raise
                        state['chunks'][str(page)]={'status':'failed','attempt':2,'error_type':type(exc).__name__}
                    else:
                        runner.validate_output(paper,[page],out)
                        payload=out.model_dump(mode='json')
                        state['chunks'][str(page)]={'status':'validated','attempt':2,'output':payload,
                            'output_sha256':fingerprint(payload),'facts':len(out.facts)}
                    save()
                facts=[]
                for key,c in state['chunks'].items():
                    if c['status']!='validated':continue
                    if fingerprint(c['output'])!=c['output_sha256']:raise ValueError('continuation checksum changed')
                    out=ingest.ChunkFacts.model_validate(c['output'])
                    runner.validate_output(paper,[int(key)],out)
                    if out.paper and (normalize_name(out.paper.title)!=normalize_name(paper.title)
                            or out.paper.arxiv_id!=paper.identity or out.paper.version!=paper.version):
                        raise ValueError('continuation title/identity conflict')
                    facts.extend(out.facts)
                kept,rejected=runner.valid_subset(ctx,paper,facts)
                guard()
                if oldpath.read_bytes()!=original_bytes:raise ValueError('original ten ledger changed')
                state.update(status='writing',accepted_facts=len(kept),extracted_facts=len(facts),reject_audit=rejected);save()
                rows=ingest.write_rows(ctx,paper,kept) if kept and paper.title else []
                supplied=checks(ctx,rows);counts=lake_counts(ctx)
                ctx.lake.close();ctx=None
                ctx=open_context(BUILD/'kdb.toml',BUILD/'kdb',model=raw['model'])
                reopened=lake_counts(ctx);supplied=checks(ctx,rows)
                if reopened!=counts:raise ValueError('continuation reopen mismatch')
                if rows:
                    target=ctx.lake.con.execute('select title,arxiv_id,version,media from papers where arxiv_id=?',[info['id']]).fetchall()
                    if len(target)!=1 or tuple(target[0])!=(paper.title,paper.identity,paper.version,paper.sha256):
                        raise ValueError('reopened identity mismatch')
                guard()
                state.update(status='partial' if rows else 'failed',complete=False,
                    coverage_review_complete=False,semantic_review_pending=True,written_rows=len(rows),counts=reopened,**supplied)
                save()
                result={k:state[k] for k in ('status','complete','accepted_facts','extracted_facts','written_rows','counts','check_errors','validation','grounding')}
                result.update(paper_id=info['id'],before_counts=before,independent_reopen_verified=True,
                    total_pages=info['pages'],validated_pages=sum(c['status']=='validated' for c in state['chunks'].values()),
                    failed_pages=sum(c['status']=='failed' for c in state['chunks'].values()),
                    deferred_pages=sum(c['status']=='deferred' for c in state['chunks'].values()),
                    rejected_facts=len(rejected),model_requests=usage.requests,input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,source_transition=provenance,
                    elapsed_seconds=round(time.monotonic()-started,3),original_state_unchanged=oldpath.read_bytes()==original_bytes)
                atomic_json(folder/'result.json',result)
                atomic_json(BUILD/'first-ten-ten-continuation-result.json',result)
                if json.loads((folder/'result.json').read_text())!=result:raise ValueError('continuation result readback mismatch')
                return {k:v for k,v in result.items() if k!='source_transition'}
            except BaseException as exc:
                if state['status']!='writing':state['status']='failed'
                state['diagnostic']=diagnose(exc);save()
                raise
        finally:
            if ctx is not None:ctx.lake.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['recover9','diagnose9','ten-preflight','ten','continue10-preflight','continue10'])
    p.add_argument('--approved-prepare-sha256')
    args=p.parse_args(argv)
    output=sys.stdout
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            raw,papers,closure,guard=setup_context()
            if args.mode=='recover9':result=recover_nine(raw,papers,closure,guard)
            elif args.mode=='diagnose9':result=diagnose_nine(raw,papers,closure,guard)
            elif args.mode.startswith('continue10'):
                result=continue_ten(raw,papers,closure,guard,args.approved_prepare_sha256,
                                    preflight=args.mode=='continue10-preflight')
            else:result=run_ten(raw,papers,closure,guard,preflight=args.mode=='ten-preflight')
        print(json.dumps(result),file=output,flush=True)
        return 0
    except BaseException as exc:
        result={'status':'blocked_or_failed','mode':args.mode,'diagnostic':diagnose(exc)}
        atomic_json(BUILD/('first-ten-'+args.mode+'-failure.json'),result)
        print(json.dumps(result),file=output,flush=True)
        return 2

if __name__=='__main__':raise SystemExit(main())
