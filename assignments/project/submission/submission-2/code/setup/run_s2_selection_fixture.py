"""Bounded fictional local-model selection, original writer and independent reopen."""
from pathlib import Path
import sys,contextlib,json,logging,tomllib,os
ROOT=Path('C:/Users/clane/Documents/AI project');sys.path[:0]=[str(ROOT/'agent'),str(ROOT/'setup')]
from fpdf import FPDF
from kdbagent import cli,ingest
from kdbagent.ingest_selection import extract_page
from kdbagent.lake import open_context
from pydantic_ai.usage import RunUsage
from recover_first_ten import make_model,checks
from run_local_remaining import atomic_json,check_config,exclusive
OUT=ROOT/'setup/s2-selection-live-fictional'

def main():
    OUT.mkdir(exist_ok=False);bundle=OUT/'kdb';(bundle/'papers').mkdir(parents=True)
    pdf=bundle/'papers/9901.00011.pdf'
    d=FPDF(unit='pt',format='letter');d.set_title('Fictional Amber Policy Study');d.set_subject('arXiv:9901.00011v1');d.add_page();d.set_font('Helvetica',size=10)
    for n,line in enumerate(['Fictional Amber Policy Study arXiv:9901.00011v1','We introduce AmberNet, a software policy model for robot control.','AmberNet is our proposed model and predicts robot actions.','AmberData is a dataset with no collection method reported here.']):d.text(55,80+25*n,line)
    d.output(str(pdf));cfg=OUT/'kdb.toml';cfg.write_text('base_url = "http://127.0.0.1:11434/v1"\nmodel = "qwen3.5:4b-q4_K_M"\ncontext = 32768\nreasoning_effort = "none"\n')
    assert cli.main(['--config',str(cfg),'--kdb',str(bundle),'lake','init','--team','fictional-s2'])==0
    raw=tomllib.loads(cfg.read_text());check_config(raw)
    with exclusive(OUT):
        ctx=open_context(cfg,bundle,model=raw['model']);original=pdf.read_bytes();usage=RunUsage();reports=[]
        try:
            paper=ingest.register(ctx,pdf);out=extract_page(ctx,paper,1,make_model(raw),usage,90,on_report=reports.append)
            atomic_json(OUT/'private-extraction.json',{'reports':reports,'output':out.model_dump(mode='json')})
            rows=ingest.write_rows(ctx,paper,out.facts);checks(ctx,rows);ctx.lake.close();ctx=None
            ctx=open_context(cfg,bundle);models=ctx.lake.con.execute('SELECT title FROM models').fetchall();datasets=ctx.lake.con.execute('SELECT count(*) FROM datasets').fetchone()[0];checked=checks(ctx,rows)
            result={'status':'passed' if models==[('AmberNet',)] and datasets==0 else 'failed_semantic_acceptance','models':models,'datasets':datasets,'checks':checked,'model_requests':usage.requests,'source_unchanged':pdf.read_bytes()==original,'independent_reopen':True,'mode':'fresh-source-id-writer-v1'}
            atomic_json(OUT/'verification.json',result)
            return 0 if result['status']=='passed' else 2
        finally:
            if ctx is not None:ctx.lake.close()
if __name__=='__main__':
    logging.disable(logging.CRITICAL)
    scratch=Path('C:/Users/clane/AppData/Local/hermes/cache/scratch/s2-live');scratch.mkdir(exist_ok=True)
    for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(scratch)
    with open(ROOT/'setup/s2-selection-live-fictional-private.log','w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):code=main()
    print((OUT/'verification.json').read_text());raise SystemExit(code)
