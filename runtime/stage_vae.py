"""Stage-selective VAE policies on the accepted balanced 768x1024 geometry.
No temporal reuse, no transformer modifications. Keep polyphase independent of
PCA by excluding all upsample child convolutions from the learned policies.
"""
import math
from .deep_vae import materialize, policy_rows
from .consolidation import PolyphaseUpsample

# Exact nine successful assignments in v0.3.5 prior-encode calibration.
PRIOR_ENCODE={
    'down.1.block.0.conv2':.5,'down.1.block.1.conv1':.5,
    'down.1.block.1.conv2':.5,'down.2.block.0.conv2':.5,
    'down.2.block.1.conv1':.75,'down.2.block.1.conv2':.5,
    'down.1.block.0.conv1':.5,'down.2.block.0.conv1':.5,
    'down.3.block.0.conv2':.5,
}
POLYPHASE=('up.1.upsample','up.2.upsample','up.3.upsample')


def valid_rows(report,family,keep):
    rows=policy_rows(report,family,keep)
    return [r for r in rows if '.upsample.' not in r['name']]


def prior_rows(report):
    lookup={(r['name'],r['keep']):r for k in (.5,.75) for r in valid_rows(report,'pca',k)}
    absent=[n for n,k in PRIOR_ENCODE.items() if (n,k) not in lookup]
    if absent:raise ValueError('Prior PCA assignment unavailable: '+', '.join(absent))
    return [lookup[(n,k)] for n,k in PRIOR_ENCODE.items()]


def pick(report,family,keep,tile,*,deep=False,coverage=1.):
    rows=valid_rows(report,family,keep)
    if deep:rows=[r for r in rows if r['shape'][0]<=tile[0]/4 and r['shape'][1]<=tile[1]/4]
    return rows[:math.ceil(len(rows)*coverage)]


def merge_rows(prior,new):
    """New experiment wins; don't also edit descendants of replaced blocks."""
    names=[r['name'] for r in new]
    result=[r for r in prior if not any(r['name']==n or r['name'].startswith(n+'.') or n.startswith(r['name']+'.') for n in names)]+list(new)
    check_disjoint([r['name'] for r in result])
    return result


def check_disjoint(names):
    for i,n in enumerate(names):
        if any(n==m or n.startswith(m+'.') or m.startswith(n+'.') for m in names[i+1:]):raise ValueError('Overlapping module replacements: '+n)


def build(core,rows,bases,polyphase=POLYPHASE):
    mods={}
    for phase,rr in rows.items():mods.update(materialize(core,phase,rr,bases[phase]))
    for n in polyphase:
        full='decoder.'+n
        mods[full]=PolyphaseUpsample(core.get_submodule(full))
    check_disjoint(list(mods))
    return mods


def summarize(rows):
    return {phase:[{k:r[k] for k in ('name','family','keep','rank','macs','shape')} for r in rr] for phase,rr in rows.items()}
