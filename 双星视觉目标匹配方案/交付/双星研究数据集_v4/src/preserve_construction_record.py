"""Preserve auditable draft provenance; never alter published v1/v2/v3 data."""
import json
from pathlib import Path
import shutil
import design as d


def main():
    workspace=d.ROOT.parents[1]
    draft=(workspace/'.codex_tmp/satellite-v4/draft01').resolve()
    assert draft.is_relative_to((workspace/'.codex_tmp/satellite-v4').resolve())
    dest=d.ROOT/'provenance/draft01_metadata'
    if dest.exists():raise FileExistsError('Draft record already preserved')
    dest.mkdir(parents=True)
    for name in ['src','configs']:
        shutil.copytree(draft/name,dest/name,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['generation_log.jsonl','pilot_validation.json','inspect_design.py']:
        if (draft/name).exists():shutil.copy2(draft/name,dest/name)
    records=dest/'completed_sequence_records';records.mkdir()
    for p in (draft/'data').glob('S*/complete.json'):
        shutil.copy2(p,records/(p.parent.name+'.json'))
    failed=draft/'data/S0351.partial/evaluation_only'
    shutil.copytree(failed,dest/'rejected_S0351_truth')
    (dest/'README.md').write_text('# 首轮工作草稿记录\n\n此目录不是最终数据集。保留首轮源码、配置、已完成文件的哈希记录，以及因 PSF 尾部含共同身份被拒绝的 S0351 真值。\n\n首轮 399 对图像和 1 对未完成图像可由对应源码和种子重建；不在最终 400 对中混用。最终数据统一位于 ../../data。这里的脚本属于历史记录，不应替代最终 src。\n',encoding='utf-8')
    d.c.save_json(d.ROOT/'reports/construction_provenance.json',dict(draft_complete_records=len(list(records.glob('*.json'))),
        rejected_sequence='S0351',reason='shared target 1 deposited PSF-tail signal despite disjoint center visibility',
        preserved_under='provenance/draft01_metadata',final_data_separate=True))
    print('Preserved draft provenance; no data deletion performed.')


if __name__=='__main__':main()
