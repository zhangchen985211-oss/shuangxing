"""Schema-only reader adapter around the frozen independent verifier.

On disk, cases are ID-keyed labels. The frozen verifier expects list entries
with an embedded id. Adapt that representation in memory only; neither
predictions, ground truth, hashes, metrics, nor gate definitions are changed.
"""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/20261203_v4_psf_mode_disagreement_synthetic_v1'


def adapt_labels(document):
    if not isinstance(document,dict) or not isinstance(document.get('cases'),dict):
        raise ValueError('Expected the registered ID-keyed label-map schema')
    return {**deepcopy(document),'cases':[{'id':key,**deepcopy(value)} for key,value in document['cases'].items()]}


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def main():
    correction=json.loads((OUT/'scoring_correction_registration.json').read_bytes())
    for relative,expected in correction['source_sha256'].items():
        if digest(ROOT/relative)!=expected:raise RuntimeError(f'Scoring adapter source changed: {relative}')
    for relative,expected in correction['locked_artifacts_sha256'].items():
        if digest(ROOT/relative)!=expected:raise RuntimeError(f'Frozen prediction changed: {relative}')
    evaluation_lock=json.loads((OUT/'evaluation_lock.json').read_bytes())
    if evaluation_lock['scoring_correction_registration_sha256']!=digest(OUT/'scoring_correction_registration.json'):
        raise RuntimeError('Evaluation is not bound to the schema correction registration')
    path=ROOT/'reports/verify_v4_psf_mode_disagreement_20261203.py'
    spec=importlib.util.spec_from_file_location('_mode_disagreement_schema_only_private_verifier',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    read_original=module.read
    label_path=OUT/'labels/sequences.json'

    def read_compatible(requested):
        document=read_original(requested)
        return adapt_labels(document) if Path(requested)==label_path else document

    module.read=read_compatible
    module.main()


if __name__=='__main__':main()
