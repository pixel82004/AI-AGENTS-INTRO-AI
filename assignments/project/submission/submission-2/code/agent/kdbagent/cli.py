"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sqlite3
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError
from .exporting import export
from pydantic_ai.exceptions import AgentRunError

from . import ask, ingest
from . import lake as KL
from .analyses import AnalysisError, save_answer
from .citations import CitationError, render, resolve
from .display import DisplayError, render_regions, show_inline
from .history import History, git_state


def _ingest_integer(name):
    """Argparse converter sharing the programmatic API's integer bounds."""
    low, high = ingest.OPTION_BOUNDS[name]
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{name} must be an integer in {low}..{high}') from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f'{name} must be an integer in {low}..{high}')
        return value
    return parse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument('--candidates-only',action='store_true',help='read-only, incomplete model-mention diagnostic; writes reports, never lake rows')
    i.add_argument('--entity-roles',action='store_true',help='opt-in candidate-only entity roles/aliases and bounded coverage; semantic review pending')
    i.add_argument('--training-links',action='store_true',help='opt-in source-backed dataset/training proposals; requires --entity-roles --candidates-only; never writes factual rows')
    i.add_argument('--results',action='store_true',help='opt-in numerical result proposals; requires --training-links --entity-roles --candidates-only; ruled tables need exact anchors; never writes rows')
    i.add_argument('--result-stages',action='store_true',help='opt-in prose-only per-result primary/condition requests; requires --results --training-links --entity-roles --candidates-only; rejects detected ruled tables')
    i.add_argument('--candidate-dir',type=Path,help='diagnostic reports outside the bundle/lake; default: candidate-runs next to kdb')
    i.add_argument('--start-page',type=int,help='first original PDF page for candidate entities (candidate mode only)')
    i.add_argument('--end-page',type=int,help='last original PDF page for candidate entities (candidate mode only)')
    i.add_argument('--request-limit',type=int,help='whole candidate-run request limit, 1..12')
    i.add_argument('--retries',type=int,help='candidate output retries, 0..2')
    i.add_argument('--pages-per-chunk', type=_ingest_integer('pages_per_chunk'), default=None,
                   help='pages per extraction chunk, 1..100 (default: 3)')
    i.add_argument('--request-output-tokens', type=_ingest_integer('request_output_tokens'), default=None,
                   help='response token limit, 1..32768; must fit context // 4 '
                        '(default: min(model setting, 2048, context // 4))')
    i.add_argument('--cumulative-output-tokens', type=_ingest_integer('cumulative_output_tokens'), default=None,
                   help='output tokens across requests/retries per chunk, 1..262144 (default: 8192)')
    i.add_argument('--timeout-seconds', type=_ingest_integer('timeout_seconds'), default=None,
                   help='whole-chunk deadline and per-request timeout, 1..600 seconds '
                        '(default: 120-second chunk deadline; existing request timeout)')
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    a.add_argument("--json", action="store_true", help="machine-readable answer and resolved citations")
    a.add_argument("--native-output", action="store_true",
                   help="opt in to provider-native Answer JSON schema; requires compatible native output and tools")
    a.add_argument("--out", type=Path, help="directory for highlighted-region PNGs")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations; no model needed")
    h.add_argument("--paper", help="exact arXiv ID cited by an answer")
    h.add_argument("--limit", type=int, default=50)
    h.add_argument("--offset", type=int, default=0)
    h.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if args.cmd=='ingest':
        specific=('candidate_dir','start_page','end_page','request_limit','retries')
        if not args.candidates_only and any(getattr(args,k) is not None for k in specific):
            p.error('candidate-specific options require --candidates-only')
        if args.entity_roles and not args.candidates_only:
            p.error('--entity-roles requires --candidates-only')
        if args.training_links and not (args.entity_roles and args.candidates_only):
            p.error('--training-links requires --entity-roles --candidates-only')
        if args.result_stages and not (args.results and args.training_links and args.entity_roles and args.candidates_only):
            p.error('--result-stages requires --results --training-links --entity-roles --candidates-only')
        if args.results and not (args.training_links and args.entity_roles and args.candidates_only):
            p.error('--results requires --training-links --entity-roles --candidates-only')
        if args.candidates_only and (args.pages_per_chunk is not None or args.origin is not None):
            p.error('--candidates-only does not accept --pages-per-chunk or --origin')
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        elif args.cmd == "history":
            return _history(root, args)
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {_safe_error(e)}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong,
            CitationError, DisplayError, AnalysisError, ask.QuestionRunError,
            duckdb.Error, sqlite3.Error, PermissionError, ValueError) as e:
        print(f"kdb {name}: {_safe_error(e)}", file=sys.stderr)
        return 1
    return 0


def _ingest(toml: Path, root: Path, args) -> int:
    if getattr(args,'candidates_only',False):
        return _ingest_candidates(toml,root,args)
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, _settings(cfg))
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin,
                             **{name: getattr(args, name) for name in ingest.OPTION_BOUNDS
                                if getattr(args, name, None) is not None})
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    return 1 if done.checked.errors else 0


def _ingest_candidates(toml,root,args):
    """An explicit diagnostic mode, never an ingest completion or persistence permit."""
    from . import candidate_reports as reports
    from .ingest_candidates import extract_candidates
    base=Path(args.candidate_dir or root.absolute().parent/'candidate-runs').resolve()
    run=None;cfg=None
    try:
        setup_error=None;protected=[root]
        try:
            lake_cfg=KL.lake_config(toml)
        except Exception as error:
            # No lake protection can be inferred from malformed configuration.
            # Only reuse a previously linked, config/root-bound report location.
            protected=reports.previous_protection(base,toml,root)
            setup_error=error
        else:
            protected.append(Path(lake_cfg.catalog).parent)
            if '://' not in lake_cfg.data_path:protected.append(Path(lake_cfg.data_path))
        run=reports.begin(base,args.pdf,protected=protected,config_path=toml,root=root)
        if setup_error is not None:raise setup_error
        # Model settings/credentials and PDF bytes are touched only after invalidation.
        cfg=config.load(toml)
        run['pdf_sha256']=reports.digest(args.pdf)
        model=config.model_from(cfg)
        settings=_settings(cfg);settings.setdefault('temperature',0)
        options={name:getattr(args,name) for name in
                 ('start_page','end_page','request_limit','retries','request_output_tokens',
                  'cumulative_output_tokens','timeout_seconds') if getattr(args,name,None) is not None}
        if args.entity_roles:options['entity_roles']=True
        if args.training_links:options['training_links']=True
        if args.results:options['results']=True
        if args.result_stages:options['result_stages']=True
        ctx=KL.open_context(toml,root,model=cfg.model)
        try:
            before=ctx.lake.snapshot()
            actions=ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()[0]
            result=extract_candidates(ctx,args.pdf,model,cfg.context,settings,
                run_id=run['run_id'],expected_pdf_sha256=run['pdf_sha256'],**options)
            if before!=ctx.lake.snapshot() or actions!=ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()[0]:
                raise ValueError('candidate diagnostic changed lake state')
        finally:ctx.lake.close()
        result.summary.update(model=cfg.model,snapshot_before=before,snapshot_after=before,
                              action_count_unchanged=True)
        folder=reports.finish(base,run,artifact=result.artifact,summary=result.summary)
        print(json.dumps({**result.summary,'eligible_for_ingestion':False,
                          'artifact_path':str(folder/'artifact.json'),
                          'manifest_path':str(folder/'manifest.json')},indent=2))
        return 0  # Successful diagnostic, NOT a completed paper (explicit in JSON).
    except Exception as exc:
        if run is not None:
            coverage=getattr(exc,'candidate_coverage',None)
            counters=('requested_page_count','scanned_page_count','processed_page_count',
                      'planned_batch_count','processed_batch_count','failed_batch_count',
                      'eligible_source_count','unresolved_source_count','unattempted_batch_count')
            # Never serialize arbitrary model/SDK exception attributes or bodies.
            if isinstance(coverage,dict) and all(type(coverage.get(k)) is int and coverage[k]>=0 for k in counters):
                run['coverage_failure']={k:coverage[k] for k in counters}
                for key in ('result_requested_stage_count', 'result_processed_stage_count', 'result_model_request_count'):
                    if type(coverage.get(key)) is int and coverage[key] >= 0:
                        run['coverage_failure'][key] = coverage[key]
                run['coverage_failure']['incomplete']=True
            try:reports.finish(base,run,error_type=type(exc).__name__)
            except Exception:pass  # Latest running/failed status never permits reuse.
        message=_safe_error(exc)
        if cfg is not None and cfg.api_key and cfg.api_key!='local':
            message=message.replace(cfg.api_key,'[redacted]')
        print('kdb ingest candidate diagnostic failed: '+message,file=sys.stderr)
        return 1


def _safe_error(error):
    message = str(error)
    key = os.environ.get('OPENROUTER_API_KEY')
    return message.replace(key, '[redacted]') if key else message


def _settings(cfg):
    settings = dict(config.settings_from(cfg))
    settings.setdefault('timeout', 60)
    return settings


def _usage(result):
    usage = result.usage
    if callable(usage):
        usage = usage()
    return {name: getattr(usage, name) for name in ('input_tokens', 'output_tokens', 'requests', 'tool_calls')
            if hasattr(usage, name)}


def _ask(toml, root, args):
    cfg = config.load(toml)
    guard.check(args.question, cfg.context)
    agent = ask.make_agent(config.model_from(cfg), _settings(cfg),
                           **({'native_output': True} if getattr(args, 'native_output', False) else {}))
    ctx = KL.open_context(toml, root, model=cfg.model)
    history = History(root.parent / 'history.sqlite')
    commit, dirty = git_state(root)
    snapshot = ctx.lake.snapshot()
    recorded = False
    record = None
    operations = {name: {'status': 'not_started', 'error': None}
                  for name in ('show', 'save') if getattr(args, name)}
    active_operation = None
    try:
        result = ask.answer_run(agent, ctx, args.question, context=cfg.context, capture_wire=True)
        answer = result.output
        refs = resolve(ctx, answer)
        if ctx.lake.snapshot() != snapshot:
            raise ValueError('The lake changed while answering; rerun against a stable snapshot.')
        refs_data = [asdict(ref) for ref in refs]
        record = history.record(question=args.question, answer=answer.model_dump(), citations=refs_data,
                                model=cfg.model, usage=_usage(result),
                                conversation=json.loads(result.all_messages_json()), commit=commit,
                                snapshot=snapshot, dirty=dirty, operations=operations)
        recorded = True
        images = []
        saved = None
        if args.show:
            active_operation = 'show'
            images = render_regions(ctx, refs, args.out or root.parent / 'evidence' / record) if refs else []
            if not args.json:
                for image in images:
                    show_inline(image)
            operations['show']['status'] = 'succeeded'
            history.update_operations(record, operations)
            active_operation = None
        if args.save:
            active_operation = 'save'
            saved = save_answer(ctx, args.question, answer)
            operations['save']['status'] = 'succeeded'
            history.update_operations(record, operations)
            active_operation = None
        if args.json:
            print(json.dumps({'answer': answer.model_dump(), 'citations': refs_data, 'history_id': record,
                              'snapshot': snapshot, 'commit': commit, 'working_tree_dirty': dirty,
                              'images': [str(path) for path in images], 'saved_analysis': saved}, indent=2))
        else:
            print(render(answer, refs))
            for image in images:
                print('Highlighted evidence: ' + str(image))
            if saved:
                print('Saved analysis: ' + saved)
            print(f'History: {record}; lake snapshot: {snapshot}; commit: {commit or "uncommitted"}'
                  + (' (working tree has uncommitted changes)' if dirty else ''))
        return 0
    except Exception as error:
        # Exception bodies can contain provider payloads/credentials. Persist only
        # a type and our own operation label, never arbitrary exception text.
        safe_error = f'{type(error).__name__}: requested {active_operation or "question"} operation failed.'
        if isinstance(error, ask.QuestionRunError):
            safe_error = 'QuestionRunError: question safety/context budget exceeded or run failed.'
        safe_error += ' diagnostics=' + json.dumps(ask.failure_metadata(error), sort_keys=True)
        if recorded and record is not None:
            if active_operation:
                operations[active_operation] = {'status': 'failed', 'error': safe_error}
            history.update_operations(record, operations, error=safe_error)
        if not recorded:
            history.record(question=args.question, answer={'status': 'error'}, citations=[], model=cfg.model,
                           usage={'unavailable': True}, conversation=[], commit=commit, snapshot=snapshot,
                           error=safe_error, dirty=dirty, operations=operations)
        raise ask.QuestionRunError(safe_error) from None
    finally:
        ctx.lake.close()


def _history(root, args):
    if not 1 <= args.limit <= 999 or args.offset < 0:
        raise ValueError('Use a history limit of 1..999 and a nonnegative offset.')
    rows = History(root.parent / 'history.sqlite').entries(paper=args.paper, limit=args.limit + 1, offset=args.offset)
    more = len(rows) > args.limit
    rows = rows[:args.limit]
    if args.json:
        print(json.dumps({'entries': rows, 'has_more': more,
                          'next_offset': args.offset + len(rows) if more else None}, indent=2))
        return 0
    if not rows:
        print('No question history' + (f' cites paper {args.paper}.' if args.paper else '.'))
        return 0
    for row in rows:
        print(f'\n{row["created_at"]} [{row["id"]}]\nQ: {row["question"]}')
        if row['error']:
            print('Operational error: ' + row['error'])
        if row['answer'].get('answerable') is False:
            print('Cannot answer: ' + row['answer'].get('note', 'Supporting evidence is missing.'))
        elif row['answer'].get('answerable') is True:
            for claim in row['answer'].get('claims', []):
                print(claim['text'])
        for name, operation in row['operations'].items():
            print(f'{name}: {operation["status"]}')
        for ref in row['citations']:
            print(f'  [{ref.get("number", "?")}] {ref.get("paper", "Source")}, page {ref.get("page")}: '
                  + str(ref.get('quote') if ref.get('quote') is not None else ref.get('value')))
        print(f'Model: {row["model"]}; snapshot: {row["snapshot"]}; commit: {row["commit"] or "uncommitted"}; '
              f'tokens: {row["usage"]}')
    if more:
        print(f'Additional history available: use --offset {args.offset + len(rows)}.')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
