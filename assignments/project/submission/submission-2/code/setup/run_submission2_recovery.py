"""Fresh recovery from snapshot59: opt-in source-ID extraction, ORIGINAL writer.
All assigned text, model payloads and actual changed rows remain inside this program.
"""
from pathlib import Path
import sys,os,json,shutil,types,contextlib,logging,time,traceback,datetime,subprocess,hashlib,tomllib
ROOT=Path('C:/Users/clane/Documents/AI project');SETUP=ROOT/'setup';AGENT=ROOT/'agent'
sys.path[:0]=[str(SETUP),str(AGENT)]
import run_local_remaining as r
import recover_first_ten as recovery
from verify_first_ten_export import inventory,file_sha,table_digest,encoded,holdout_check
from kdb_tools.export import restore
from kdb_tools.lake import load_config
from kdbagent.lake import open_context
from pydantic_ai.usage import RunUsage
PILOT='--pilot' in sys.argv
BASE=SETUP/'submission1-current-20261207';OUT=SETUP/('submission2-recovery-20261207-pilot-v3' if PILOT else 'submission2-recovery-20261207');BUILD=OUT/'working'
DEADLINE=90 if PILOT else 900
PDF=Path('C:/Users/clane/Downloads/2510.13626v3.pdf')
EXPECTED_SHA='661de08e0ed1bb4bb4774177cac9fafa94f06b5385fa2f4107a1927b9a4aada7'
TABLES=('papers','models','datasets','trained_on','results','contested','analyses','computations')
INFO=None

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def write(name,obj):r.atomic_json(OUT/name,obj)
def protected():
    roots={'phase1':BASE,'original_bundle':AGENT/'kdb','original_lake':AGENT/'lake','frozen_first_ten':SETUP/'submission-first-ten-20261206','prior_submission2':SETUP/'submission-two-20261206-2139-c27e','interrupted_library_bundle':SETUP/'local-library-20261206/kdb','interrupted_library_lake':SETUP/'local-library-20261206/lake','failed_submission2_current':SETUP/'submission2-current-20261207'}
    result={k:inventory(p) for k,p in roots.items() if p.exists()}
    ledgers=SETUP/'local-library-20261206'
    result['interrupted_ledgers']={str(p.relative_to(ledgers)):file_sha(p) for p in ledgers.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.lock') and 'code' not in p.parts}
    return result

def snapshot(ctx,label):
    result={'snapshot':ctx.lake.snapshot(),'tables':{t:table_digest(ctx.lake,'main',t) for t in TABLES},'system':{t:table_digest(ctx.lake,'kdb',t) for t in ('media','action_log')},'bundle':inventory(ctx.root),'checks':recovery.checks(ctx,[])}
    rows={}
    for t in TABLES:
        cur=ctx.lake.con.execute('SELECT * FROM "'+t+'"');cols=[x[0] for x in cur.description];rows[t]=[dict(zip(cols,row)) for row in cur.fetchall()]
    write('private-'+label+'-rows.json',rows)
    media=[]
    for sha,key,size in ctx.lake.con.execute('SELECT sha256,object_key,bytes FROM kdb.media').fetchall():
        data=ctx.store.get(key);need(hashlib.sha256(data).hexdigest()==sha and len(data)==size,'media_hash_size');media.append((sha,size))
    result['media']=sorted(media)
    return result,rows

def authorized(p):
    need(p==INFO,'exact_authorized_tuple_required');need(file_sha(p['path'])==EXPECTED_SHA,'holdout_mutated')

def categories(exc):
    result=recovery.diagnose(exc);chain=[];seen=set();cur=exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur));item={'type':type(cur).__name__};status=getattr(cur,'status_code',None)
        if type(status)is int:item['http_status']=status
        chain.append(item);cur=cur.__cause__ or cur.__context__
    result['categories']=chain;return result

def main():
    global INFO
    OUT.mkdir(exist_ok=False);report={'status':'preparing','complete':False,'semantic_review_pending':True,'baseline_commit':'cba3cbd997689789073df6ca694da86c43041c8d','baseline_snapshot':59,'model_requests':0,'process_pid':os.getpid()};write('status.json',report)
    ctx=None;frozen=None
    try:
        ps=subprocess.run(['powershell.exe','-NoProfile','-Command',"Get-CimInstance Win32_Process | Where-Object {$_.Name -match 'python|duckdb'} | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"],text=True,capture_output=True,check=True)
        processes=json.loads(ps.stdout or '[]');processes=[processes] if isinstance(processes,dict) else processes
        active=[p for p in processes if p['ProcessId']not in (os.getpid(),os.getppid()) and 'AI project' in (p.get('CommandLine') or '')]
        need(not active,'other_project_python_active');report['other_active_project_processes']=0
        from pypdf import PdfReader
        need(file_sha(PDF)==EXPECTED_SHA,'attached_PDF_hash');reader=PdfReader(PDF);need(len(reader.pages)==32 and not reader.is_encrypted,'PDF_parseability');report['pdf']={'path':str(PDF),'sha256':EXPECTED_SHA,'bytes':PDF.stat().st_size,'pages':32,'parseable':True,'metadata_title_nonempty':bool(str((reader.metadata or {}).get('/Title') or '').strip())}
        need(json.loads((SETUP/'submission2-readiness-20261207.json').read_text())['status']=='passed','native_readiness_failed')
        need(json.loads((SETUP/'s2-selection-live-fictional/verification.json').read_text())['status']=='passed','fictional_live_gate')
        if not PILOT:
            pilot=json.loads((SETUP/'submission2-recovery-20261207-pilot-v3/verification.json').read_text())
            need(pilot['status']=='partial_update_verified' and pilot['export_restore_verified'],'real_pilot_gate')
        write('source-transition.json',{'baseline_sources':{p.name:file_sha(p) for p in (BASE/'code/kdbagent').glob('*.py')},'current_sources':{p.name:file_sha(p) for p in (AGENT/'kdbagent').glob('*.py')},'mode':'fresh-source-id-writer-v1','historical_fingerprints_rewritten':False,'candidate_artifacts_replayed':False})
        frozen=protected();write('protected-before.json',frozen)
        need(not BUILD.exists(),'fresh_restore_required');restore(BASE/'export/ethan-bunagan-59',BUILD);shutil.copytree(BASE/'kdb',BUILD/'kdb')
        need(file_sha(BUILD/'kdb/papers/2510.13626.pdf')==EXPECTED_SHA,'matching_seed_PDF_hash')
        cfgpath=BUILD/'kdb.toml';cfgpath.write_text('base_url = "http://127.0.0.1:11434/v1"\nmodel = "qwen3.5:4b-q4_K_M"\ncontext = 32768\nreasoning_effort = "none"\n\n'+cfgpath.read_text(),encoding='utf-8')
        raw=tomllib.loads(cfgpath.read_text());r.check_config(raw);cfg=load_config(cfgpath)
        need(all(Path(p).resolve().is_relative_to(BUILD.resolve()) for p in (cfg.catalog,cfg.data_path)),'restore_path_escape')
        # Byte-identical attached PDF is passed through the existing bundle registration path.
        INFO={'id':'2510.13626','version':'2510.13626v3','origin':'https://arxiv.org/pdf/2510.13626v3','sha256':EXPECTED_SHA,'pages':32,'path':str(BUILD/'kdb/papers/2510.13626.pdf')};authorized(INFO)
        closure={str(p):file_sha(p) for p in [Path(__file__),SETUP/'run_local_remaining.py',SETUP/'run_local_library.py',SETUP/'run_free_library.py',SETUP/'recover_first_ten.py',SETUP/'recover_local_paper_title.py',cfgpath,*sorted((AGENT/'kdbagent').glob('*.py'))]}
        provenance={'closure':closure,'paper':INFO,'baseline_commit':report['baseline_commit'],'baseline_archive_sha256':file_sha(BASE/'lake-export.zip'),'controller':'exact existing run_local_remaining.process_paper bytecode; only exact authorized holdout eligibility substituted in isolated globals','budgets':{'paper_seconds':DEADLINE,'page_seconds':90,'request_limit':20,'request_output':4096,'cumulative_output':49152,'retries':1},'prior_attempt':'both failed attempts and immutable snapshot59 remain protected; no historical facts replayed','no_model_or_validator_weakening':True,'mode':'fresh-source-id-writer-v1','source_selection_coverage':'all uniquely located 1/2/3-line prose windows; not alias or semantic coverage certification'};write('provenance.json',provenance)
        def guard():
            need(all(file_sha(p)==h for p,h in closure.items()),'runtime_closure_changed');authorized(INFO)
        with r.exclusive(BUILD):
            ctx=open_context(cfgpath,BUILD/'kdb',model=raw['model']);before,oldrows=snapshot(ctx,'before');write('before.json',before)
            expected=json.loads((BASE/'verification.json').read_text())['source_state']
            need(before['snapshot']==59 and before['tables']==expected['tables'] and before['system']==expected['system'],'baseline_restore_mismatch');holdout_check(ctx.lake,BUILD/'kdb')
            need(ctx.lake.con.execute('SELECT count(*) FROM papers WHERE arxiv_id=?',[INFO['id']]).fetchone()[0]==0,'holdout_preexisting')
            usage=RunUsage();model=recovery.make_model(raw);title_calls=0
            from recover_local_paper_title import resolve_identity
            def title(paper,seconds):
                nonlocal title_calls
                guard();need(title_calls==0 and usage.requests<20,'title_budget');title_calls+=1
                return resolve_identity(paper.pdf,model,context=raw['context'],usage=usage,timeout_seconds=min(45,seconds))
            glob=dict(r.process_paper.__globals__);glob['check_paper']=authorized
            process=types.FunctionType(r.process_paper.__code__,glob,r.process_paper.__name__,r.process_paper.__defaults__,r.process_paper.__closure__);process.__kwdefaults__=dict(r.process_paper.__kwdefaults__)
            need(process.__code__ is r.process_paper.__code__ and glob['validate_output']is r.validate_output and glob['valid_subset']is r.valid_subset,'controller_changed')
            from kdbagent.ingest_selection import extract_page
            def extractor(paper,page,seconds):
                guard()
                return extract_page(ctx,paper,page,model,usage,seconds,context=raw['context'],
                    on_report=lambda value:write('private-source-selection-page-'+str(page)+'.json',value))
            def traced_extract(paper,page,seconds):
                started=time.monotonic();write('live-progress.json',{'status':'extracting','page':page,'requests_before':usage.requests,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()})
                try:
                    out=extractor(paper,page,seconds)
                    write('page-diagnostic-'+str(page)+'.json',{'page':page,'status':'validated_by_extractor','facts':len(out.facts),'seconds':round(time.monotonic()-started,3),'requests':usage.requests});return out
                except Exception as exc:
                    write('page-diagnostic-'+str(page)+'.json',{'page':page,'status':'failed','seconds':round(time.monotonic()-started,3),'requests':usage.requests,'diagnostic':categories(exc)});raise
            report.update(status='inference_started',before_snapshot=59);write('status.json',report);failure=None
            try:
                result=process(ctx,INFO,OUT,traced_extract,timeout_seconds=DEADLINE,run_fingerprint=r.fingerprint(provenance),checkpoint=lambda:r.data_checkpoint(ctx,BUILD),title_resolver=title)
                write('ingestion-result.json',result);report['ingestion']=result
            except Exception as exc:
                failure=categories(exc);write('failure.json',failure)
            report.update(model_requests=usage.requests,input_tokens=usage.input_tokens,output_tokens=usage.output_tokens,title_calls=title_calls,failure=failure)
            ctx.lake.close();ctx=None;ctx=open_context(cfgpath,BUILD/'kdb',model=raw['model']);after,newrows=snapshot(ctx,'after');write('after.json',after)
            diff={};private_diff={};unrelated_changed=0
            for t in TABLES:
                a={x['iri']:x for x in oldrows[t]};b={x['iri']:x for x in newrows[t]};added=[b[k] for k in b.keys()-a.keys()];removed=[a[k] for k in a.keys()-b.keys()];changed=[{'before':a[k],'after':b[k]} for k in a.keys()&b.keys() if encoded(a[k])!=encoded(b[k])]
                # A modified old record must explicitly carry new target evidence; preserve all other old rows.
                for item in changed:
                    refs=item['after'].get('evidence') or [];refs=json.loads(refs) if isinstance(refs,str) else refs
                    if not any(ref.get('sha256')==EXPECTED_SHA for ref in refs):unrelated_changed+=1
                unrelated_changed+=len(removed);diff[t]={'added':len(added),'removed':len(removed),'changed':len(changed),'unchanged':len(a)-len(removed)-len(changed)};private_diff[t]={'added':added,'removed':removed,'changed':changed}
            write('private-row-changes.json',private_diff);need(unrelated_changed==0,'unrelated_instance_rows_changed')
            page_diff={k:len(s) for k,s in [('added',after['bundle'].keys()-before['bundle'].keys()),('removed',before['bundle'].keys()-after['bundle'].keys()),('changed',{k for k in before['bundle'].keys()&after['bundle'].keys() if before['bundle'][k]!=after['bundle'][k]})]}
            target_rows=ctx.lake.con.execute('SELECT count(*) FROM papers WHERE arxiv_id=?',[INFO['id']]).fetchone()[0]
            report.update(row_diff=diff,bundle_file_diff=page_diff,after_snapshot=after['snapshot'],counts={t:v['rows'] for t,v in after['tables'].items()},checks=after['checks'],target_paper_rows=target_rows,action_delta=after['system']['action_log']['rows']-before['system']['action_log']['rows'],media_delta=after['system']['media']['rows']-before['system']['media']['rows'],unrelated_instance_rows_unchanged=True)
            ctx.lake.close();ctx=None
            from kdb_tools.diff import lake_diff
            actiondiff=lake_diff(cfg,BUILD/'kdb',59,after['snapshot']);write('private-official-diff.json',{'extra':actiondiff.extra,'findings':[str(x) for x in actiondiff.findings]});report['official_diff']={'errors':actiondiff.errors,'warnings':actiondiff.warnings,'findings':len(actiondiff.findings)}
            statepath=OUT/'local-2510.13626.json'
            if statepath.exists():
                state=json.loads(statepath.read_text());report['coverage']={'total_pages':32,'validated':sum(c['status']=='validated' for c in state['chunks'].values()),'failed':sum(c['status']=='failed' for c in state['chunks'].values()),'deferred':sum(c['status']=='deferred' for c in state['chunks'].values()),'running':sum(c['status']=='running' for c in state['chunks'].values()),'unattempted':32-len(state['chunks'])};report['coverage']['accepted_facts']=state.get('accepted_facts',0);report['coverage']['extracted_facts']=state.get('extracted_facts',0)
            selection_reports=[json.loads(p.read_text()) for p in OUT.glob('private-source-selection-page-*.json')]
            report['source_batch_coverage']={'definition':'Independent source batches fully validated; page payload validation alone is not complete page coverage.','pages_with_reports':len(selection_reports),'fully_scanned_source_pages':sum(x['deferred_batches']==0 and x['failed_batches']==0 for x in selection_reports),'partial_source_pages':sum(x['deferred_batches']>0 or x['failed_batches']>0 for x in selection_reports),'processed_batches':sum(x['processed_batches'] for x in selection_reports),'failed_batches':sum(x['failed_batches'] for x in selection_reports),'deferred_batches':sum(x['deferred_batches'] for x in selection_reports),'deferred_selections':sum(len(x['deferred']) for x in selection_reports),'complete':False}
            guard();report['protected_unchanged']=protected()==frozen;need(report['protected_unchanged'],'protected_changed')
            meaningful=sum(d['added']+d['changed'] for t,d in diff.items() if t!='papers')>0
            if meaningful and target_rows==1 and failure is None:
                done=subprocess.run([sys.executable,'-B','-m','kdbagent.cli','--config',str(cfgpath),'--kdb',str(BUILD/'kdb'),'export',str(OUT/'export')],cwd=AGENT,capture_output=True,timeout=300)
                write('export-cli.json',{'exit_code':done.returncode,'stdout_sha256':hashlib.sha256(done.stdout).hexdigest(),'stderr_sha256':hashlib.sha256(done.stderr).hexdigest()});need(done.returncode==0,'export_failed')
                exports=list((OUT/'export').glob('*/manifest.json'));need(len(exports)==1,'export_manifest_count');export=exports[0].parent
                manifest=json.loads(exports[0].read_text());need(manifest['snapshot']==after['snapshot'],'export_snapshot')
                for rel,h in manifest['files'].items():need(file_sha(export/rel)==h,'export_file_hash')
                shutil.copytree(BUILD/'kdb',OUT/'kdb');restore(export,OUT/'restored');ctx=open_context(OUT/'restored/kdb.toml',OUT/'kdb');restored,_=snapshot(ctx,'restored');ctx.lake.close();ctx=None;need(restored==after,'export_restore_mismatch')
                report.update(export_restore_verified=True,export_path=str(export),restore_config=str(OUT/'restored/kdb.toml'),status='partial_update_verified')
            else:report.update(status='failed_no_meaningful_instance_update',export_restore_verified=False)
            report['protected_unchanged']=protected()==frozen;need(report['protected_unchanged'],'protected_final_changed');write('verification.json',report);write('status.json',report)
    except Exception as exc:
        report.update(status='blocked_or_failed',diagnostic=categories(exc));write('status.json',report)
    finally:
        if ctx is not None:ctx.lake.close()
    return 0 if report['status']=='partial_update_verified' else 2

if __name__=='__main__':
    logging.disable(logging.CRITICAL);os.environ['PYDANTIC_AI_NO_BANNER']='1'
    scratch=Path('C:/Users/clane/AppData/Local/hermes/cache/scratch/submission2-recovery');scratch.mkdir(exist_ok=True)
    for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(scratch)
    # The report folder itself must be created by main; raw paper logs stay private outside it initially.
    with open(SETUP/(OUT.name+'-private-program.log'),'w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):code=main()
    print((OUT/'status.json').read_text());raise SystemExit(code)