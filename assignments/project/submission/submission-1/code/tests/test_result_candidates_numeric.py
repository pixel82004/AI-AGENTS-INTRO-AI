"""Numeric regressions from independent M4 probes; generated fiction only."""
import pytest
from fpdf import FPDF
from test_starter import ctx, initialized, project, paper
from test_result_candidates import CONDITIONS, RESULT, run, table_choice, result_choice
from test_training_links import offline
from test_ingest_candidates import make_pdf
from test_ingest_pipeline import seed_terms


def ruled(ctx, cell):
    path = ctx.root/'papers'/'9901.00001v2.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Copper Study'); doc.set_subject('arXiv:9901.00001v2')
    doc.add_page(); doc.set_font('Helvetica', size=18)
    doc.text(40, 45, 'Fictional Copper Study'); doc.set_font('Helvetica', size=10)
    doc.text(40, 70, 'arXiv:9901.00001v2')
    doc.text(40, 90, 'CopperBot is a fictional robot model.')
    doc.text(40, 125, CONDITIONS)
    for y in [190, 220, 250]: doc.line(40, y, 300, y)
    for x in [40, 165, 300]: doc.line(x, 190, x, 250)
    for x, y, text in [(48,210,'Model'), (173,210,'success rate'),
                       (48,240,'CopperBot'), (173,240,cell)]: doc.text(x,y,text)
    doc.output(str(path)); seed_terms(ctx,path)
    return path


@pytest.mark.parametrize('cell,value', [
    ('42.5 (17.5)',17.5), ('42.5 +/- 3.0',3.0), ('42.5 42.5',42.5)])
def test_cell_internal_multiple_numbers_defer_despite_exact_geometry(ctx,cell,value):
    pdf = ruled(ctx,cell)
    def callback(prompt,*args):
        out = table_choice(prompt.replace(cell,'42.5'),*args)
        if 'RESULT_SELECTION:' in prompt: out['items'][0]['value'] = value
        return out
    result,_ = run(ctx,pdf,callback)
    assert not [f for f in result.facts if f.kind == 'result']
    assert result.summary['result_deferred_count'] == 1
    assert 'ambiguous_numeric_binding' in result.summary['result_deferred'][0]['reasons']
    assert result.summary['result_semantics_verified'] is False
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


def prose(ctx, printed='42.5', trial_text='12', value=42.5, count=12):
    line = RESULT.replace('42.5',printed)
    condition = CONDITIONS.replace('12 trials',trial_text+' trials')
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',condition],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',line]])
    seed_terms(ctx,pdf)
    def callback(prompt,*args):
        out = result_choice(prompt.replace(condition,CONDITIONS).replace(line,RESULT),*args)
        if 'RESULT_SELECTION:' in prompt:
            out['items'][0]['value'] = value
            out['items'][0]['trials']['count'] = count
        return out
    return run(ctx,pdf,callback)[0]


@pytest.mark.parametrize('mode',['prose','table','trials'])
def test_malformed_comma_grouping_never_normalized(ctx,mode):
    with pytest.raises(ValueError,match='scale|trial-count'):
        if mode == 'prose': prose(ctx,printed='4,2.5')
        elif mode == 'trials': prose(ctx,trial_text='1,2')
        else:
            pdf = ruled(ctx,'4,2.5')
            run(ctx,pdf,lambda prompt,*args: table_choice(prompt.replace('4,2.5','42.5'),*args))


@pytest.mark.parametrize('printed,value', [
    ('42.5x',42.5), ('42.5/2',42.5), ('4.25e-3',3),
    ('+42.5',42.5), ('--42.5',42.5), ('42,50',4250)])
def test_unsupported_complete_result_tokens_reject(ctx,printed,value):
    with pytest.raises(ValueError,match='scale'):
        prose(ctx,printed=printed,value=value)


@pytest.mark.parametrize('printed,count', [
    ('-12',12), ('+12',12), ('12.5',5), ('1/2',2),
    ('1e2',2), ('12x',12), ('12,00',1200), ('1,2',12)])
def test_trial_counts_cannot_use_sign_exponent_suffix_or_fraction_tail(ctx,printed,count):
    with pytest.raises(ValueError,match='trial-count'):
        prose(ctx,trial_text=printed,count=count)


@pytest.mark.parametrize('printed,value,trial_text,count', [
    ('1,234.5',1234.5,'1,200',1200), ('1,234,567.25',1234567.25,'12',12),
    ('-42.5',-42.5,'12',12), ('42.500',42.5,'12',12)])
def test_exact_grouped_decimal_and_negative_tokens_remain_supported(ctx,printed,value,trial_text,count):
    result = prose(ctx,printed=printed,value=value,trial_text=trial_text,count=count)
    fact = next(f for f in result.facts if f.kind == 'result')
    assert fact.value == value and fact.trials == count
    assert printed in fact.quote
    assert result.summary['result_deferred_count'] == 0


@pytest.mark.parametrize('printed,value', [
    ('42.5000000000000001',42.5), ('-42.5000000000000001',-42.5),
    ('9007199254740993',9007199254740992.0)])
def test_distinct_decimal_source_must_not_collapse_to_selected_float(ctx,printed,value):
    with pytest.raises(ValueError,match='scale|precision'):
        prose(ctx,printed=printed,value=value)


def test_table_precision_not_rescued_by_cell_geometry(ctx):
    printed = '42.5000000000000001'
    pdf = ruled(ctx,printed)
    with pytest.raises(ValueError,match='scale|precision'):
        run(ctx,pdf,lambda prompt,*args: table_choice(prompt.replace(printed,'42.5'),*args))


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf'),True])
def test_nonfinite_and_boolean_selection_still_rejected(value):
    from pydantic import ValidationError
    from kdbagent.result_selection import ResultChoice
    item = dict(entity='CopperBot',source_id=1,format='prose',value=value,
                metric='success rate',task=None,benchmark=None,suite=None,
                embodiment=None,perturbation=None,trials=None)
    with pytest.raises(ValidationError): ResultChoice.model_validate(item)


def test_grouped_decimal_table_cell_supported_without_changing_quote(ctx):
    printed = '1,234.5'
    pdf = ruled(ctx,printed)
    def callback(prompt,*args):
        out = table_choice(prompt.replace(printed,'42.5'),*args)
        if 'RESULT_SELECTION:' in prompt: out['items'][0]['value'] = 1234.5
        return out
    result,_ = run(ctx,pdf,callback)
    fact = next(f for f in result.facts if f.kind == 'result')
    assert fact.quote == printed and fact.value == 1234.5
    assert fact.table_cell is not None


def test_negative_result_does_not_match_unsigned_selection(ctx):
    with pytest.raises(ValueError,match='scale'):
        prose(ctx,printed='-42.5',value=42.5)


def test_result_original_allowed_page_guard(ctx):
    import hashlib
    import json
    from kdbagent import ingest_candidates as backend
    from kdbagent.result_selection import extract_results, ResultChoices
    from kdbagent.ingest import Paper
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'], [CONDITIONS], [RESULT]])
    seed_terms(ctx,pdf)
    sources = []
    for page in [1,2,3]:
        _,records,_ = backend.candidates(pdf,page,entity_roles=True,training_links=True)
        for record in records: sources.append({**record,'id':len(sources)+1})
    def ask(label,schema,prompt,allowed):
        context = json.loads(prompt.split('CONTEXT:\n')[1])
        assert allowed == context['allowed_pages'] == [3]
        assert [p['page'] for p in context['source_pages']] == [3]
        sid = lambda quote: next(r['id'] for r in sources if r['quote'] == quote)
        condition = sid(CONDITIONS)
        item = dict(entity='CopperBot',source_id=sid(RESULT),format='prose',value=42.5,
                    metric='success rate',
                    **{slot:{'term':term,'source_ids':[condition]} for slot,term in
                       [('task','CopperTask'),('benchmark','CopperBench'),
                        ('suite','CopperSuite'),('embodiment','CopperArm')]},
                    perturbation=None,trials={'count':12,'source_ids':[condition]})
        return ResultChoices.model_validate({'items':[item]})
    paper = Paper(pdf,hashlib.sha256(pdf.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='outside supplied pages'):
        extract_results(ctx,paper,sources,[{'entity':'CopperBot','role':'model'}],[],ask,[3])
