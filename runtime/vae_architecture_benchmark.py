"""Direct 4K benchmark for original-VAE architectural compression.
Tests low-rank convolution, internal residual width and depth pruning of the
original VAE, while keeping the latent interface and the rest of the pipeline
unchanged. Uses eager VAE execution for modified candidates to avoid compile
confounds during architecture exploration.
"""
import contextlib
import copy
import inspect
import time
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p, lifecycle as life, compile_cache as cc
from .execution import Unavailable, RestoreFailure, capabilities
from .execution_benchmark import render
from .standalone_benchmark import ImageSRStandaloneBenchmark
from .temporal_uhd_benchmark import isolated_session
from .quantized import load_policy, validate_layout
from .spatial import grouped_tile_plan
from .full_neural_benchmark import actual_render, geometry, quality_gate, FRAMES
from .vae_pareto import eligible, timed
from .precision import error_metrics
from .pareto import quality
from .residency_benchmark import source_stats


def _make_conv(in_c, out_c, kernel, padding, *, bias, device, dtype):
    return torch.nn.Conv2d(in_c, out_c, kernel_size=kernel, stride=1, padding=padding, bias=bias, device=device, dtype=dtype)


class LowRankConv(torch.nn.Module):
    def __init__(self, m, keep_ratio):
        super().__init__()
        if not eligible(m):
            raise ValueError('Unsupported convolution layout')
        w = m.weight.detach().float().reshape(m.out_channels, -1)
        rank_full = min(w.shape)
        rank = max(1, min(rank_full, int(round(rank_full * keep_ratio / 16)) * 16 if rank_full >= 64 else int(round(rank_full * keep_ratio))))
        # Economy output-space decomposition; avoid full wide-matrix SVD workspace.
        if w.shape[0] <= w.shape[1]:
            _, vectors = torch.linalg.eigh(w @ w.T)
            U = vectors[:, -rank:].flip(1).contiguous()
            Vh = U.T @ w
            S = torch.ones(rank, device=w.device)
        else:
            U, S, Vh = torch.linalg.svd(w, full_matrices=False)
            U, S, Vh = U[:, :rank], S[:rank], Vh[:rank]
        device = m.weight.device
        dtype = m.weight.dtype
        k = m.kernel_size[0]
        pad = m.padding[0]
        self.rank = rank
        self.keep_ratio = keep_ratio
        self.approx = torch.nn.Sequential(
            _make_conv(m.in_channels, rank, k, pad, bias=False, device=device, dtype=dtype),
            _make_conv(rank, m.out_channels, 1, 0, bias=m.bias is not None, device=device, dtype=dtype),
        )
        self.approx[0].weight.data.copy_(Vh.reshape(rank, m.in_channels, k, k).to(dtype))
        self.approx[1].weight.data.copy_((U * S.unsqueeze(0)).reshape(m.out_channels, rank, 1, 1).to(dtype))
        if m.bias is not None:
            self.approx[1].bias.data.copy_(m.bias.detach().to(dtype))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.approx(x)


def residual_eligible(m):
    # Only recognized unconditional FLUX residual blocks; preserve the external width.
    if type(m).__name__ != 'ResnetBlock':return False
    a,b,n=(getattr(m,k,None) for k in ('conv1','conv2','norm2'))
    return (eligible(a) and eligible(b) and isinstance(n,torch.nn.GroupNorm)
            and a.out_channels==b.in_channels==n.num_channels and n.affine
            and n.num_channels%n.num_groups==0 and n.num_groups>=8
            and getattr(m,'temb_proj',None) is None)

class NarrowResidual(torch.nn.Module):
    """Remove whole hidden GroupNorm groups and corresponding adjacent kernels.
    Original residual path, nonlinearities, external channel count stay intact.
    """
    def __init__(self,m,keep):
        super().__init__()
        if not residual_eligible(m):raise ValueError('Unsupported residual block')
        a,b,n=m.conv1,m.conv2,m.norm2
        g=n.num_groups
        c=n.num_channels//g
        ng=max(1,min(g,round(g*keep)))
        # Rank by downstream filter energy and affine scaling; no fitted weights.
        score=(b.weight.detach().float().square().sum((0,2,3))*n.weight.detach().float().square()).reshape(g,c).sum(1)
        groups=score.topk(ng).indices.sort().values
        idx=(groups[:,None]*c+torch.arange(c,device=groups.device)).flatten()
        self.block=copy.copy(m)
        self.block._modules=m._modules.copy()
        # A shallow Module copy otherwise inherits live calibration hooks. Calling
        # the candidate recursively triggers the original probe and corrupts rows.
        for attr in ('_forward_hooks','_forward_pre_hooks','_forward_hooks_with_kwargs',
                     '_forward_hooks_always_called','_forward_pre_hooks_with_kwargs',
                     '_backward_hooks','_backward_pre_hooks'):
            hooks=getattr(self.block,attr,None)
            if hooks is not None:setattr(self.block,attr,type(hooks)())
        kw=dict(device=a.weight.device,dtype=a.weight.dtype)
        self.block.conv1=_make_conv(a.in_channels,len(idx),a.kernel_size,a.padding,bias=a.bias is not None,**kw)
        self.block.conv2=_make_conv(len(idx),b.out_channels,b.kernel_size,b.padding,bias=b.bias is not None,**kw)
        self.block.norm2=torch.nn.GroupNorm(ng,len(idx),eps=n.eps,affine=True,**kw)
        with torch.no_grad():
            self.block.conv1.weight.copy_(a.weight[idx])
            self.block.conv2.weight.copy_(b.weight[:,idx])
            if a.bias is not None:self.block.conv1.bias.copy_(a.bias[idx])
            if b.bias is not None:self.block.conv2.bias.copy_(b.bias)
            self.block.norm2.weight.copy_(n.weight[idx])
            self.block.norm2.bias.copy_(n.bias[idx])
        self.rank=len(idx)
        self.calls=0
        self.eval().requires_grad_(False)
    def forward(self,*args,**kwargs):
        self.calls+=1
        return self.block(*args,**kwargs)

class SkipResidual(torch.nn.Module):
    def __init__(self,m,keep=0):
        super().__init__()
        if not residual_eligible(m) or m.conv1.in_channels!=m.conv2.out_channels:raise ValueError('Cannot bypass residual block')
        self.calls=0
    def forward(self,x,*args,**kwargs):
        self.calls+=1
        return x

FAMILIES={'lowrank':(LowRankConv,(.75,.5,.25)), 'width':(NarrowResidual,(.875,.75,.5)), 'depth':(SkipResidual,(0.,))}

@torch.inference_mode()
def architecture_calibration(s,prepared,phase):
    part=getattr(s.eager.core,'encoder' if phase=='encode' else 'decoder')
    th,tw=s.tile
    data=[prepared[:1,:th,:tw],prepared[-1:,-th:,-tw:]]
    if phase=='decode':
        t=s.K.resolve_t(4,s.creativity,s.model.baked)
        ti=torch.tensor([s.K.t_index(t,s.model.baked)],device=s.device,dtype=torch.long)
        scale=s.K.VAE_SCALE
        zs=[s.eager.encode(x).float()*scale for x in data]
        data=[(z-float(t)*s.replica(s.replica.core,z.to(s.device,torch.float32),ti).float().to(z.device))/scale for z in zs]
    call=s.eager.encode if phase=='encode' else s.eager.decode
    mods={n:m for n,m in part.named_modules() if n and (eligible(m) or residual_eligible(m))}
    shapes={}
    hooks=[]
    def observe(n):
        def hook(m,args):
            h,w=args[0].shape[-2:]
            layers=[m] if eligible(m) else [m.conv1,m.conv2]
            shapes[n]=(h,w,sum(h*w*l.in_channels*l.out_channels*l.kernel_size[0]**2 for l in layers))
        return hook
    try:
        for n,m in mods.items():hooks.append(m.register_forward_pre_hook(observe(n)))
        call(data[0])
    finally:
        for h in hooks:h.remove()
    results={}
    for family,(builder,ratios) in FAMILIES.items():
        choices=[n for n in shapes if shapes[n][0]*shapes[n][1]*max((mods[n].in_channels,mods[n].out_channels) if eligible(mods[n]) else (mods[n].conv1.in_channels,mods[n].conv1.out_channels,mods[n].conv2.out_channels))<=32_000_000 and (eligible(mods[n]) and mods[n].kernel_size==(3,3) if family=='lowrank' else residual_eligible(mods[n]) and (family!='depth' or mods[n].conv1.in_channels==mods[n].conv2.out_channels))]
        # Focus on costly layers at several spatial resolutions, limit probe scratch.
        chosen=sorted(choices,key=lambda n:-shapes[n][2])[:6 if family=='lowrank' else 4]
        rows=[]
        for n in chosen:
            m=mods[n]
            for keep in ratios:
                v.interrupt()
                r={'name':n,'keep':keep,'shape':list(shapes[n][:2]),'macs':shapes[n][2],'samples':[]}
                rows.append(r)
                try:
                    v.sync(s.device)
                    tick=time.perf_counter()
                    candidate=builder(m,keep).eval().requires_grad_(False)
                    v.sync(s.device)
                    r['setup_wall_s']=time.perf_counter()-tick
                    def probe(module,args,expected):
                        # Remove this hook while replaying original forward (avoid recursion).
                        handle.remove()
                        ref,base=timed(lambda:module(*args),s.device)
                        out,wall=timed(lambda:candidate(*args),s.device)
                        r['samples'].append(dict(error_metrics(ref,out),reference_ms=base*1000,candidate_ms=wall*1000,speedup=base/max(wall,1e-9),replay_mae=float((ref.float()-expected.float()).abs().mean())))
                    for d in data:
                        handle=m.register_forward_hook(probe)
                        try:call(d)
                        finally:handle.remove()
                    del candidate
                except Exception as e:
                    if v.cancellation(e):raise
                    r['error']=f'{type(e).__name__}: {str(e)[:300]}'
                    # An OOM is not an ordinary failed candidate: abort this session.
                    if isinstance(e,torch.cuda.OutOfMemoryError):raise
        results[family]=rows
    return results

def choose_architecture(rows,threshold):
    selected={}
    gain={}
    for r in rows:
        samples=r.get('samples',[])
        if 'error' in r or len(samples)!=2:continue
        if not all(q['relative_rmse']<=threshold and q['replay_mae']<=.002 and q['speedup']>1.05 for q in samples):continue
        saving=min(q['reference_ms']-q['candidate_ms'] for q in samples)
        if saving>gain.get(r['name'],0):
            selected[r['name']]=r['keep']
            gain[r['name']]=saving
    return selected

@contextlib.contextmanager
def swapped_conv_scope(core, policies, builder):
    saved = []
    swapped = {}
    try:
        for phase, spec in policies.items():
            part = getattr(core, 'encoder' if phase == 'encode' else 'decoder')
            for name, keep_ratio in spec.items():
                orig = part.get_submodule(name)
                parent, _, attr = name.rpartition('.')
                owner = part.get_submodule(parent) if parent else part
                repl = builder(orig, keep_ratio)
                saved.append((owner, attr, orig))
                setattr(owner, attr, repl)
                swapped[f'{phase}.{name}'] = repl
        yield swapped
    finally:
        for owner, attr, module in reversed(saved):
            setattr(owner, attr, module)


class ImageSRVAEArchitectureBenchmark(ImageSRStandaloneBenchmark):
    DESCRIPTION = 'Direct 4K benchmark for original-VAE low-rank, actual residual channel narrowing, and residual depth pruning. All candidates reconstruct every frame.'

    @torch.inference_mode()
    def evaluate(self, model, vae, clips, input_limit, creativity, overlap, vae_checkpoint):
        import nodes, folder_paths
        cases = p.parse_clips(clips)
        if len(cases) != 1:
            raise ValueError('Use one trimmed moving 720p video with 4 consecutive frames')
        device = torch.device(model.patcher.load_device)
        if device.type != 'cuda':
            raise ValueError('CUDA required')
        policy = load_policy()
        validate_layout(model.patcher.model, policy)
        cls = nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader = nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:
            raise RuntimeError('Install original LVNodes')
        upstream = cls()
        K = inspect.getmodule(type(upstream)).K
        path = folder_paths.get_full_path('vae', vae_checkpoint)
        if not path or not str(path).lower().endswith('.safetensors'):
            raise ValueError('Select matching conventional FLUX ae.safetensors')
        cap = capabilities()
        key, identity = cc.namespace(device, cap)
        user = Path(folder_paths.get_user_directory()) if callable(getattr(folder_paths, 'get_user_directory', None)) else Path(folder_paths.get_output_directory()).parent / 'user'
        cache = user / 'kandinsky_compile_cache' / key
        root = Path(folder_paths.get_output_directory()) / 'kandinsky_imagesr_video_reports' / f'v{v.VERSION}-vae-architecture-{uuid.uuid4().hex[:10]}'
        label, clip, first = cases[0]
        case = {'label': label, 'first_frame': first}
        report = dict(version=v.VERSION, kind='vae_architecture_pareto', case=case, cache_namespace=key, cache_identity=identity, capabilities=cap,
                      vae_checkpoint=vae_checkpoint, gpu_name=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                      vae_dtype=str(vae.vae_dtype), creativity=creativity, overlap=overlap, requested_frames=FRAMES,
                      trials=[], controls=[], sessions={}, calibration={}, status='running',
                      evaluation_instructions='Standalone full-resolution lossless PNGs of first and last measured frames. Compare each with compiled-control; eager-control is a matched baseline for modified VAE candidates. Flag only unacceptable candidates. No SBS. All candidates reconstruct every frame.\n')
        started = time.perf_counter()
        reference = None
        baseline = None

        def trial(name, fn, ref=None, base=None):
            v.interrupt()
            v.log('VAE architecture Pareto: ' + name)
            r = {'trial': name, 'status': 'running'}
            report['trials'].append(r)
            try:
                y, detail = fn()
                r.update(detail, status='complete', output_sha256=life.hashes(y), warm_fps_including_preparation=(FRAMES - 1) / (detail['warm_wall_s'] + sum(prep_times[1:])))
                if ref is not None:
                    r['per_frame'] = [quality(ref[i:i+1], y[i:i+1], x[i:i+1]) for i in range(len(y))]
                    r['quality_gate'] = quality_gate(r['per_frame'])
                    if base is not None:
                        r['warm_speedup_vs_matched_control'] = r['warm_fps_including_preparation'] / base['warm_fps_including_preparation']
                        r['provisional_speed_quality_gate'] = r['quality_gate'] and r['warm_speedup_vs_matched_control'] > 1.03 and r.get('compiled_graph_count_stable') is not False
                if reference is not None and ref is not reference:
                    r['vs_compiled_control'] = [quality(reference[i:i+1], y[i:i+1], x[i:i+1]) for i in range(len(y))]
                    r['warm_speedup_vs_compiled_control'] = r['warm_fps_including_preparation']/baseline['warm_fps_including_preparation']
                media = {}
                errs = []
                for i in (0, len(y) - 1):
                    tmp = {}
                    p.export_images(root, 1, first + i, name, y[i:i+1], None, tmp)
                    media.update(tmp['diagnostic_media'])
                    errs.extend(tmp['diagnostic_media_errors'])
                r.update(diagnostic_media=media, diagnostic_media_errors=errs)
                return y, r
            except Exception as e:
                if v.cancellation(e) or isinstance(e, RestoreFailure):
                    raise
                r.update(status='skipped' if isinstance(e, Unavailable) else 'failed', error=f'{type(e).__name__}: {str(e)[:1000]}', execution_telemetry=getattr(e, 'execution_telemetry', None))
            return None, r

        def sentinel(name, initial=None):
            y, r = render(upstream, model, vae, x[:1], creativity, overlap, 'BF16', policy, rect, False, False, 'existing', group_size=1)
            r.update(trial=name, status='complete', output_sha256=life.hashes(y))
            report['controls'].append(r)
            if initial is not None:
                r['exact_vs_initial'] = r['output_sha256'] == initial['output_sha256']
                r['recovery'] = life.recovery_check(r, initial)
                if not r['recovery']['passed']:
                    raise RestoreFailure('BF16 recovery failed; restart ComfyUI')
            return r

        try:
            x = life.decode_sequence(loader, clip, first, input_limit, case, frames_requested=FRAMES)
            case['source_stats'] = source_stats(x)
            if tuple(x.shape[1:]) != (720, 1280, 3):
                raise ValueError('Requires 1280x720 RGB working frames')
            if any(s['near_black_fraction'] > .98 and s['mean'] < .025 for s in case['source_stats'][:2]):
                raise ValueError('Trim black opening')
            rect = True
            try:
                plan = grouped_tile_plan(K, 720, 1280, 2, int(model.tile), overlap, True)
            except ValueError as e:
                if 'No smaller aligned' not in str(e):
                    raise
                rect = False
                plan = grouped_tile_plan(K, 720, 1280, 2, int(model.tile), overlap, False)
            tile = plan[:2]
            parts = []
            prep_times = []
            for i in range(FRAMES):
                tick = time.perf_counter()
                parts.append(v.resize(x[i:i+1], 2160, 3840))
                prep_times.append(time.perf_counter() - tick)
            prepared = torch.cat(parts)
            del parts
            report['preparation_wall_s'] = prep_times
            report['baseline_geometry'] = geometry(K, tile, overlap)
            sentinel('warmup-BF16')
            initial = sentinel('initial-BF16')

            def track(name, fn, *, eager=False):
                info = {}
                report['sessions'][name] = info
                try:
                    with isolated_session(upstream, model, vae, path, device, tile, creativity, overlap, policy, cache, info, phase='eager' if eager else None) as s:
                        th, tw = tile
                        tick = time.perf_counter()
                        s.full(prepared[:1, :th, :tw])
                        info['warmup_tile_wall_s'] = time.perf_counter() - tick
                        fn(s)
                    info['status'] = 'complete'
                except Exception as e:
                    if v.cancellation(e) or isinstance(e, RestoreFailure):
                        raise
                    info.update(status='failed', error=f'{type(e).__name__}: {str(e)[:1200]}')
                info['post_track_cleanup'] = life.release(device)
                sentinel('recovery-after-' + name, initial)

            def compiled(s):
                nonlocal reference, baseline
                reference, baseline = trial('compiled-control', lambda: actual_render(s, prepared))
                if reference is None:
                    raise RuntimeError('Compiled baseline unavailable')

            track('compiled-control', compiled)
            if reference is None:
                raise Unavailable('Cannot compare without direct UHD compiled control')

            def architecture(s):
                eager, er = trial('eager-control', lambda: actual_render(s, prepared), reference, baseline)
                if eager is None:
                    raise Unavailable('Matched eager VAE control unavailable')
                for phase in ('encode','decode'):
                    report['calibration'][phase]=architecture_calibration(s,prepared,phase)
                candidates=[]
                for family,(builder,_) in FAMILIES.items():
                    for phase in ('encode','decode'):
                        rows=report['calibration'][phase][family]
                        for label,threshold in (('conservative',.05),('aggressive',.12)):
                            selected=choose_architecture(rows,threshold)
                            # Avoid stacking many block deletions at once.
                            if family=='depth':selected=dict(list(selected.items())[:1 if label=='conservative' else 2])
                            pol={phase:selected}
                            name=f'{family}-{phase}-{label}'
                            if not selected or any(builder is b and pol==p for _,b,p in candidates):
                                report['trials'].append(dict(trial=name,status='skipped',reason='No distinct policy meeting two-input error and speed gates',assignments=pol))
                                continue
                            candidates.append((name,builder,pol))
                for name,builder,pol in candidates:
                    def compressed():
                        tick=time.perf_counter()
                        with swapped_conv_scope(s.eager.core,pol,builder) as q:
                            v.sync(device)
                            setup=time.perf_counter()-tick
                            y,r=actual_render(s,prepared)
                            if any(m.calls!=r['actual_calls'][n.split('.')[0]] for n,m in q.items()):raise RuntimeError('Compressed layer delivery count mismatch')
                            r.update(assignments=pol,setup_wall_s=setup,replaced_layer_calls={n:m.calls for n,m in q.items()},replacement_parameters={n:sum(t.numel() for t in m.parameters()) for n,m in q.items()},compression_builder=builder.__name__)
                            return y,r
                    y,r=trial(name,compressed,eager,er)
                    del y
                    if r['status']!='complete':raise Unavailable('Architecture session stopped after candidate failure')

            track('vae-architecture', architecture, eager=True)
            report['status'] = 'partial' if any(t['status'] == 'failed' for t in report['trials']) or any(s['status'] == 'failed' for s in report['sessions'].values()) else 'complete'
        except Exception as e:
            report.update(status='interrupted' if v.cancellation(e) else 'partial', stop_reason=f'{type(e).__name__}: {str(e).replace(str(clip), "<clip>")[:1000]}')
            if v.cancellation(e):
                raise
        finally:
            report['total_wall_before_archive_s'] = time.perf_counter() - started
            report_path = v.save_report(upstream, report)
        return {'ui': {'text': [str(report_path)]}, 'result': ()}
