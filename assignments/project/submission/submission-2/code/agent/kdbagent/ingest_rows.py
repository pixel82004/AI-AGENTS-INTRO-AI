"""Deterministic row planning. Never modify ontology pages or overwrite old claims."""
import json
import re

from kdb_tools import bundle as B, onto as O
from kdb_tools.actions.objects import UpsertObjects, read_row
from kdb_tools.validate import normalize_name
from physical_ai_kdb.rules import in_family

from .ingest_evidence import stable_id, merge_row, evidence_refs, annotate_refs, unique

CLASSES = {'papers': 'paper', 'models': 'model', 'datasets': 'dataset',
           'trained_on': 'trained-on', 'results': 'result', 'contested': 'contested'}
CONDITIONS = ('model', 'task', 'benchmark', 'suite', 'embodiment', 'perturbation',
              'trials', 'trials_reported', 'metric')
# Structural categories, not a closed list of concept labels. The course bundle
# uses collection; seed_action fixtures also use methods for collection methods.
SLOT_CATEGORIES = {'collection': {'collection', 'methods'}, 'role': {'roles'},
                   'task': {'tasks'}, 'tasks': {'tasks'},
                   'benchmark': {'benchmarks'}, 'suite': {'benchmarks'},
                   'embodiment': {'embodiments'}, 'embodiments': {'embodiments'},
                   'perturbation': {'perturbations'}, 'model_class': {'models'},
                   'modalities': {'modalities'}}



def validate_entity_names(name, aliases, refs):
    """Shared extraction/writer contract; never expand a name from context."""
    text = normalize_name(' '.join(r['quote'] for r in refs))
    for label in [name] + aliases:
        if not normalize_name(label) or normalize_name(label) not in text:
            raise ValueError(f'entity/alias {label!r} is not explicit in evidence')
    if normalize_name(name) in ('ours', 'ourmodel', 'ourbestmodel'):
        raise ValueError('resolve Ours to an explicitly evidenced model name first')


def read_table(ctx, table):
    cur = ctx.lake.con.execute('SELECT * FROM "' + table + '"')
    return [dict(zip([d[0] for d in cur.description], row)) for row in cur.fetchall()]


class Planner:
    def __init__(self, ctx, paper):
        self.ctx, self.paper = ctx, paper
        self.pending = {}
        self.refs = []
        bundle = B.load(ctx.root)
        self.ontology = O.load_ontology(bundle)
        self.terms = {p.frontmatter['iri']: p.frontmatter for p in bundle.concepts
                      if (p.frontmatter or {}).get('type') == 'Term'}
        self.pages = {p.rel: p.frontmatter or {} for p in bundle.concepts}
        self.iri_pages = {fm['iri']: rel for rel, fm in self.pages.items() if fm.get('iri')}
        self.bases = {rel.split('/')[1]: fm['base_iri'] for rel, fm in self.pages.items()
                      if fm.get('type') == 'Ontology' and fm.get('base_iri')}
        self.existing = {t: read_table(ctx, t) for t in CLASSES}

    def check_slot(self, iri, slot):
        """Classify actual path/IRI categories and explicit broader/in_scheme edges.

        An ontology extension alone is not a slot declaration. Unknown categories,
        dangling edges, cycles and conflicting categories require metadata repair,
        not a guessed type. A scheme only contributes when its page really exists.
        """
        from kdb_tools.validate import in_family as domain_in_family, term_domain
        categories, active, seen = set(), set(), set()
        known = set().union(*SLOT_CATEGORIES.values())

        def visit(rel):
            if rel in active:
                raise ValueError(f'deferred {slot} slot: cyclic ontology ancestry at {rel}')
            if rel in seen:
                return
            active.add(rel)
            fm = self.pages[rel]
            parts = rel.split('/')
            if len(parts) >= 4 and parts[2] in known:
                categories.add(parts[2])
            base = self.bases.get(term_domain(rel))
            term_iri = fm.get('iri', '')
            if base and term_iri.startswith(base):
                category = term_iri[len(base):].split('/')[0]
                if category in known:
                    categories.add(category)
            for key in ('broader', 'in_scheme'):
                edges = fm.get(key, [])
                if isinstance(edges, str) and key == 'in_scheme':
                    edges = [edges]
                if not isinstance(edges, list):
                    raise ValueError(f'deferred {slot} slot: malformed {key} metadata at {rel}')
                for edge in edges:
                    target = self.iri_pages.get(edge) if isinstance(edge, str) else None
                    if target is None and isinstance(edge, str):
                        resolved = B.resolve(self.ctx.root, rel, edge)
                        if resolved is not None:
                            try:
                                target = resolved.relative_to(self.ctx.root.resolve()).as_posix()
                            except ValueError:
                                target = None
                    if target not in self.pages:
                        raise ValueError(f'deferred {slot} slot: unresolved {key} {edge!r}')
                    if key == 'broader' and self.pages[target].get('type') != 'Term':
                        raise ValueError(f'deferred {slot} slot: broader target is not a Term')
                    if not domain_in_family(self.ontology.ancestors, term_domain(rel), term_domain(target)):
                        raise ValueError(f'deferred {slot} slot: ancestry crosses an undeclared ontology extension')
                    visit(target)
            active.remove(rel)
            seen.add(rel)

        visit(self.ontology.terms[iri])
        allowed = SLOT_CATEGORIES[slot]
        if not categories:
            raise ValueError(f'deferred {slot} slot for {iri}: no classifying category or ancestry metadata')
        if not categories <= allowed:
            raise ValueError(f'{slot} slot rejects {iri}: ontology categories {sorted(categories)}; expected {sorted(allowed)}')

    def add(self, table, row):
        key = table, row['iri']
        old = self.pending.get(key) or read_row(self.ctx, table, row['iri'])
        merged = merge_row(old, row)
        self.pending[key] = {**self.pending.get(key, {}), **merged}
        return row['iri']

    def term(self, value, family, refs, *, slot=None):
        if not value:
            raise ValueError('missing ontology condition')
        found = []
        for iri, fm in self.terms.items():
            labels = [fm.get('pref_label', '')] + fm.get('alt_labels', [])
            if value == iri or normalize_name(value) in [normalize_name(x) for x in labels]:
                if family and not in_family(self.ontology, self.ontology.terms[iri], family):
                    continue
                found.append((iri, labels))
        if len(found) != 1:
            raise ValueError(f'unknown or ambiguous {family or "ontology"} term: {value!r}; add a cited term first')
        iri, labels = found[0]
        if slot:
            self.check_slot(iri, slot)
        text = normalize_name(' '.join(r['quote'] for r in refs))
        if not any(normalize_name(label) and normalize_name(label) in text for label in labels):
            raise ValueError(f'condition {value!r} is not explicit in evidence')
        return iri

    def entity(self, table, name, aliases, refs, description=None, attributes=None):
        validate_entity_names(name, aliases, refs)
        names = {normalize_name(v) for v in [name] + aliases}
        candidates = {}
        for t in ('models', 'datasets', 'papers'):
            for row in self.existing[t] + [v for (tt, _), v in self.pending.items() if tt == t]:
                labels = [row.get('title', '')] + (row.get('aliases') or [])
                if names & {normalize_name(x) for x in labels}:
                    if t != table:
                        raise ValueError(f'entity name already belongs to {t}: {name!r}')
                    candidates[row['iri']] = row
        if len(candidates) > 1:
            raise ValueError(f'alias bridges multiple existing entities: {name!r}')
        old = next(iter(candidates.values()), None)
        iri = old['iri'] if old else stable_id(self.ctx, table, name)
        title = old['title'] if old else name
        all_aliases = unique((old.get('aliases') or []) + aliases + ([name] if name != title else [])) if old else aliases
        all_aliases = [x for x in all_aliases if normalize_name(x) != normalize_name(title)]
        row = {'iri': iri, 'title': title, 'aliases': all_aliases, 'evidence': refs}
        if description:
            row['description'] = description
        for key, value in (attributes or {}).items():
            if old and old.get(key) is not None and old[key] != value and not isinstance(value, list):
                raise ValueError(f'conflicting entity attribute {key}; preserve old assertion and resolve explicitly')
            row[key] = value
        return self.add(table, row)

    def dataset_iri(self, name):
        names = {normalize_name(name)}
        found = {row['iri'] for row in self.existing['datasets'] +
                 [r for (t, _), r in self.pending.items() if t == 'datasets']
                 if names & {normalize_name(x) for x in [row['title']] + (row.get('aliases') or [])}}
        if len(found) != 1:
            raise ValueError(f'training dataset {name!r} needs its own evidenced dataset row first')
        return found.pop()

    def fact(self, fact, refs):
        if fact.kind in ('model', 'dataset'):
            attrs = {}
            if fact.kind == 'dataset':
                if not fact.collection:
                    raise ValueError('dataset requires explicitly evidenced collection methods')
                for col, family in [('collection', 'datasets'), ('embodiments', 'robotics'),
                                    ('tasks', 'robotics'), ('modalities', None)]:
                    values = getattr(fact, col)
                    if values:
                        attrs[col] = [self.term(v, family, refs, slot=col) for v in values]
            elif fact.model_class:
                attrs['model_class'] = self.term(fact.model_class, 'robotics', refs, slot='model_class')
            self.entity('models' if fact.kind == 'model' else 'datasets', fact.entity,
                        fact.aliases, refs, fact.quote, attrs)
            return
        if fact.kind == 'benchmark':
            # Benchmarks are ontology terms, not dataset/model instances. No invented class.
            self.term(fact.entity, 'robotics', refs, slot='benchmark')
            return
        model = self.entity('models', fact.entity, fact.aliases, refs)
        if fact.kind == 'trained_on':
            if not fact.dataset or not fact.role:
                raise ValueError('trained_on needs dataset and role')
            if normalize_name(fact.dataset) not in normalize_name(' '.join(r['quote'] for r in refs)):
                raise ValueError('training dataset is not explicit in evidence')
            dataset = self.dataset_iri(fact.dataset)
            role = self.term(fact.role, 'datasets', refs, slot='role')
            key = json.dumps([model, dataset, role])
            self.add('trained_on', {'iri': stable_id(self.ctx, 'trained_on', key), 'model': model,
                                   'dataset': dataset, 'role': role, 'evidence': refs})
            return
        if fact.kind != 'result':
            raise ValueError(f'unsupported fact kind: {fact.kind}')
        if fact.value is None or not fact.metric:
            raise ValueError('result requires value and metric')
        text = ' '.join(r['quote'] for r in refs)
        # A number elsewhere on a page is not a table-cell association. A bare
        # numeric quote requires a located row-context quote enclosing that cell.
        from kdb_tools.locate import inside
        primary = refs[0]
        if fact.table_cell is None and normalize_name(fact.entity) not in normalize_name(primary['quote']):
            reliable = [r for r in refs[1:] if r['page'] == primary['page'] and
                        inside(primary['bbox'], r['bbox'], slack=0.1) and
                        normalize_name(fact.entity) in normalize_name(r['quote']) and
                        normalize_name(fact.metric) in normalize_name(r['quote'])]
            if not reliable:
                raise ValueError('ambiguous table cell: numeric evidence needs reliable enclosing row context')
        numbers = [float(v.replace(',', '')) for v in re.findall(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])', primary['quote'])]
        if fact.value not in numbers:
            raise ValueError('result value is not explicitly quoted; calculations are not supported')
        if normalize_name(fact.metric) not in normalize_name(text):
            raise ValueError('metric is not explicit in evidence')
        if fact.trials is None and fact.trials_reported is not False:
            raise ValueError('trials unknown: set trials_reported=false explicitly, never guess a count')
        trial_counts = [int(n.replace(',', '')) for n in re.findall(
            r'\b([0-9][0-9,]*)\s+(?:evaluation\s+)?trials\b', text, re.I)]
        if fact.trials is not None and (fact.trials_reported is False or fact.trials not in trial_counts):
            raise ValueError('trials conflict with reporting flag or lack explicit trial-count evidence')
        if fact.trials is None and trial_counts:
            raise ValueError('trials_reported=false conflicts with a trial count in the evidence')
        row = {'model': model, 'value': fact.value, 'metric': fact.metric,
               'trials': fact.trials, 'trials_reported': fact.trials is not None, 'evidence': refs}
        for col in ('task', 'benchmark', 'suite', 'embodiment'):
            row[col] = self.term(getattr(fact, col), 'robotics', refs, slot=col)
        if fact.perturbation:
            row['perturbation'] = self.term(fact.perturbation, 'robotics', refs, slot='perturbation')
        row['title'] = f'{fact.entity}: {fact.metric} on {fact.suite}'
        key = json.dumps([self.paper.sha256, {c: row.get(c) for c in CONDITIONS}, fact.value], sort_keys=True)
        row['iri'] = stable_id(self.ctx, 'results', key)
        self.add('results', row)

    def contests(self):
        """Preserve both reported values; link the exact evidence claims, not prose."""
        results = {r['iri']: r for r in self.existing['results']}
        results.update({iri: r for (t, iri), r in self.pending.items() if t == 'results'})
        touched = {iri for t, iri in self.pending if t == 'results'}
        existing_ids = {r['iri'] for r in self.existing['results']}
        # Existing claims precede newly inserted ones. Within one extraction batch,
        # preserve source fact order (pending is insertion ordered), never hash order.
        # Two already-existing rows have no reliable chronology here: preserve any
        # recorded dispute, but do not invent a new direction on a rerun.
        ordered = [results[r['iri']] for r in self.existing['results']]
        ordered += [r for iri, r in results.items() if iri not in existing_ids]
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                if left['iri'] in existing_ids and right['iri'] in existing_ids:
                    continue
                if not ({left['iri'], right['iri']} & touched):
                    continue
                if left.get('value') == right.get('value') or any(
                    left.get(c) != right.get(c) for c in CONDITIONS
                ):
                    continue
                lrefs, rrefs = left.get('evidence') or [], right.get('evidence') or []
                if isinstance(lrefs, str):
                    lrefs = json.loads(lrefs)
                if isinstance(rrefs, str):
                    rrefs = json.loads(rrefs)
                if not lrefs or not rrefs:
                    continue
                claim = left['iri'] + '#evidence/0'
                dispute = right['iri'] + '#evidence/0'
                self.add('contested', {'iri': stable_id(self.ctx, 'contested', json.dumps([claim, dispute])),
                                      'claim': claim, 'disputed_by': [dispute],
                                      'evidence': unique(lrefs + rrefs)})

    def finish(self):
        self.contests()
        annotate_refs(self.ctx, self.paper, self.refs)
        paths = []
        # Stage ordering ensures training/result entity references already exist.
        for table in CLASSES:
            rows = [r for (t, _), r in self.pending.items() if t == table]
            if not rows:
                continue
            params = {'class_iri': 'https://kdb.aegean.ai/vla/classes/' + CLASSES[table], 'rows': rows}
            action = UpsertObjects()
            plan = action.dry_run(self.ctx, params)
            action.submit(self.ctx, params, plan)
            paths += [table + '/' + row['iri'] for row in rows]
        return paths


def plan(ctx, paper, facts):
    """Build a complete in-memory plan; no annotations, actions or writes.

    This is validation, not an atomic transaction or a durable commit token.
    Call with the entire paper so later definitions can satisfy earlier links.
    """
    from .ingest_evidence import ensure_paper_mapping
    from .ingest_preflight import check_fact_contract
    facts = list(facts)
    for fact in facts:
        check_fact_contract(fact)
    ensure_paper_mapping(ctx, paper.identity, paper.sha256, paper.version)
    planner = Planner(ctx, paper)
    if paper.title and paper.identity:
        row = {'iri': stable_id(ctx, 'papers', paper.identity), 'title': paper.title,
               'arxiv_id': paper.identity, 'media': paper.sha256}
        if paper.version:
            row['version'] = paper.version
        planner.add('papers', row)
    # All evidence and semantic checks precede any factual action.
    pairs = [(f, evidence_refs(paper, f)) for f in facts]
    for fact, refs in sorted(pairs, key=lambda pair: pair[0].kind not in ('model', 'dataset', 'benchmark')):
        planner.fact(fact, refs)
        planner.refs.extend(refs)
    planner.contests()
    return planner


def write(ctx, paper, facts):
    """Legacy write API: validate first, then annotate and submit course actions.

    Submission is not paper-atomic; use an isolated clone for promotion workflows.
    """
    return plan(ctx, paper, facts).finish()
