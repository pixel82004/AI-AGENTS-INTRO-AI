"""Small phase-specific contracts, converted losslessly to the legacy Fact."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, create_model
from .ingest import Evidence, TableCellEvidence

class Title(Evidence):
    title: str = Field(min_length=1, description='Exact paper title copied from first-page title evidence, not a filename')

class Entity(Evidence):
    entity: str = Field(min_length=1, description='Exact entity name explicitly present in quote or support')
    sentence: str = Field(min_length=1, description='Conservative description supported only by supplied text')
    aliases: list[str] = Field(default_factory=list, description='Only explicitly evidenced alternate names')
    support: list[Evidence] = Field(default_factory=list, description='Exact additional source quotes and pages')

class Model(Entity):
    model_class: str | None = Field(default=None, description='Explicit ontology model class, otherwise null')

class Dataset(Entity):
    collection: list[str] = Field(min_length=1, description='Required explicitly evidenced collection-method labels')
    embodiments: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)

class Training(Entity):
    dataset: str = Field(min_length=1, description='Explicit named training dataset, not an evaluation inference')
    role: str = Field(min_length=1, description='Explicit training role label')

class Conditions(Evidence):
    task: str = Field(min_length=1, description='Explicit task name')
    benchmark: str = Field(min_length=1, description='Explicit benchmark name')
    suite: str = Field(min_length=1, description='Explicit suite name')
    embodiment: str = Field(min_length=1, description='Explicit robot embodiment name')
    trials: int = Field(ge=1, description='Explicitly printed evaluation trial count; never infer')

class Result(Entity):
    value: FiniteFloat = Field(description='Exact printed result value retaining the printed scale')
    metric: str = Field(min_length=1, description='Explicit metric name')
    task: str = Field(min_length=1, description='Explicit task name with evidence')
    benchmark: str = Field(min_length=1, description='Explicit benchmark with evidence')
    suite: str = Field(min_length=1, description='Explicit suite with evidence')
    embodiment: str = Field(min_length=1, description='Explicit embodiment with evidence')
    perturbation: str | None = None
    trials: int | None = Field(ge=1, description='Printed count; null is deferred without a whole-paper absence audit')
    trials_reported: bool = Field(description='True only with an explicitly evidenced count; false requires paper-wide audit')
    table_cell: TableCellEvidence | None = None

class Phase(BaseModel):
    model_config = ConfigDict(extra='forbid')
    deferred: list[str] = Field(description='Every unresolved candidate and reason; never silently omit an invalid candidate')
    not_present: bool = Field(description='True only if no candidates of this kind appear on the target pages, not globally')

SCHEMAS = {}
for kind, item in [('bibliography', Title), ('model', Model), ('dataset', Dataset),
                   ('benchmark', Entity), ('trained_on', Training), ('result', Result)]:
    fields = {'items': (list[item], Field(description='All supported candidates of this phase from target pages'))}
    if kind == 'benchmark':
        fields['conditions'] = (list[Conditions], Field(default_factory=list, description='Explicit evaluation conditions to carry into later result requests'))
    SCHEMAS[kind] = create_model(kind.title() + 'Phase', __base__=Phase, **fields)
