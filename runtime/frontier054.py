"""Dependency accounting and isolated v0.5.4 scheduling helpers."""
def interval_overlap(spans):
    """Sum of durations minus union duration; units preserved.
    Not occupancy and not a claim of independent hardware capacity.
    """
    spans=sorted((float(a),float(b)) for a,b in spans if b>=a)
    if not spans:return 0.
    total=sum(b-a for a,b in spans)
    lo,hi=spans[0]
    union=0.
    for a,b in spans[1:]:
        if a>hi:
            union+=hi-lo
            lo,hi=a,b
        else:hi=max(hi,b)
    return max(0.,total-union-(hi-lo))


def paired_samples(samples):
    import torch
    if len(samples)<2:raise ValueError('At least two real calibration samples required')
    pairs=[torch.cat((samples[i],samples[i+1]),dim=0).contiguous() for i in range(0,len(samples)-1,2)]
    if len(pairs)==1:pairs.append(torch.cat((samples[1],samples[0]),dim=0).contiguous())
    return pairs


def expected_counts(frames,active,enc_tiles,dec_tiles,batch,graph,gemms,packs,enc_pair=False,dec_pair=False):
    if frames<1 or batch not in (1,2) or active%batch or (enc_pair and enc_tiles%2) or (dec_pair and dec_tiles%2):raise ValueError('Incomplete tile batches')
    n=frames*active//batch
    return (frames*enc_tiles//(2 if enc_pair else 1),frames*dec_tiles//(2 if dec_pair else 1),0 if graph else n,0 if graph else n*gemms,0 if graph else n*packs,n if graph else 0)
