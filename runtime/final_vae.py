"""Reproduce exact measured v0.3.6 policies; no heuristic reassignment."""
import json
from pathlib import Path
from .stage_vae import valid_rows,check_disjoint


def final_policies(cal,manifest=None):
    if manifest is None:
        manifest=json.loads((Path(__file__).parent/'runtime_data/final_vae_policies.json').read_text())
    result={}
    for name in ('stacked-control','pca-decode-50','pca-deep-25-both'):
        result[name]={}
        for phase in ('encode','decode'):
            expected=manifest[name][phase]
            lookup={(r['name'],r['keep']):r for k in {r['keep'] for r in expected} for r in valid_rows(cal[phase],'pca',k)}
            rows=[]
            for e in expected:
                r=lookup.get((e['name'],e['keep']))
                if r is None or any(r[k]!=e[k] for k in ('rank','shape','family','macs')):
                    raise ValueError(f'Cannot reproduce {name}: {phase}.{e["name"]} missing or changed layout')
                rows.append(r)
            check_disjoint([r['name'] for r in rows])
            result[name][phase]=rows
    result['pca-deep-encode25-decode50']={'encode':list(result['pca-deep-25-both']['encode']),'decode':list(result['pca-decode-50']['decode'])}
    return result
