"""Best-effort passive telemetry; never holds a tensor or mapping alive."""
import os, time, weakref, json, zipfile
from pathlib import Path

_MAPPINGS={}

def track_mapping(mapping, name, size):
    def released(_):_MAPPINGS.pop(name,None)
    _MAPPINGS[name]=(weakref.ref(mapping,released),size)

def mapping_stats():
    live=[n for ref,n in list(_MAPPINGS.values()) if ref() is not None]
    return {'count':len(live),'bytes':sum(live),'scope':'live parent mmap owners, including downstream tensor views; not necessarily resident bytes'}

def snapshot(stage,worker_pid=None):
    row={'stage':stage,'time':time.time(),'parent_pid':os.getpid(),'worker_pid':worker_pid,'output_mappings':mapping_stats()}
    try:
        import psutil
        parent=psutil.Process()
        m=psutil.virtual_memory()
        row['system']={'total_bytes':m.total,'available_bytes':m.available,'used_percent':m.percent}
        def process(p):
            try:
                m=p.memory_info()
                return {'pid':p.pid,'name':p.name(),'rss_bytes':m.rss,'private_bytes':getattr(m,'private',None),'vms_bytes':m.vms}
            except (psutil.Error,OSError):return {'pid':p.pid,'unavailable':True}
        row['parent']=process(parent)
        row['children']=[process(p) for p in parent.children(recursive=True)]
        if worker_pid is not None:
            try:row['worker']=process(psutil.Process(worker_pid))
            except psutil.Error:row['worker']={'pid':worker_pid,'exited_or_unavailable':True}
    except (ImportError,OSError,RuntimeError) as e:row['telemetry_unavailable']=str(e)
    except Exception as e:row['telemetry_unavailable']=type(e).__name__+': '+str(e)
    return row

def batch_memory_warning(frames,input_bytes,output_hw,memory):
    """Advisory estimate only; actual peak depends on backend, VHS and OS."""
    available=memory.get('system',{}).get('available_bytes')
    if available is None:return None
    output_bytes=frames*int(output_hw[0])*int(output_hw[1])*3*4
    reserve=4*1024**3
    estimate=output_bytes+input_bytes+reserve
    if estimate<=available:return None
    return (f'WARNING: {frames} frames/chunk: estimated additional RAM plus reserve '
            f'{estimate/1024**3:.1f} GiB vs {available/1024**3:.1f} GiB available. '
            'Consider lowering VHS Meta Batch frames. Advisory only; actual peak may be higher.')

def capture(state,stage):
    worker=state.get('worker')
    proc=getattr(worker,'proc',None)
    row=snapshot(stage,getattr(proc,'pid',None))
    state.setdefault('memory',[]).append(row)
    return row

def record_setup(state,line):
    if state is None:return
    state.setdefault('setup_log',[]).append(str(line))
    # Only archive exact report paths emitted by this job, within the report directory.
    if 'Report (share this,' in line or 'Crash checkpoint (send if process terminates):' in line:
        try:
            path=Path(line.split('): ',1)[1]).resolve()
            root=state['report_root'].resolve()
            if path.parent==root and path.suffix=='.zip':state.setdefault('setup_reports',set()).add(path)
        except (KeyError,IndexError,OSError,ValueError):pass

def pack(state,status,worker_log=None):
    root=state['report_root']
    run=state['run_id']
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f'production-{run}-report.zip'
    tmp=dest.with_suffix('.tmp')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.glob(f'production-{run}-*.json')):z.write(path,path.name)
            z.writestr('job-summary.json',json.dumps({'status':status,'run_id':run,'backend':state.get('backend'),'frames':state.get('frames',0),'reason':state.get('reason'),'error':state.get('error'),'cleanup_error':state.get('cleanup_error'),'memory':state.get('memory',[]),'setup_report_paths':[p.name for p in sorted(state.get('setup_reports',[]))]},indent=2))
            z.writestr('setup-log.txt','\n'.join(state.get('setup_log',[])))
            z.writestr('production-log.txt','\n'.join(state.get('production_log',[])))
            if worker_log is not None and worker_log.is_file():z.write(worker_log,'worker-log.txt')
            for path in sorted(state.get('setup_reports',[])):
                if path.is_file():z.write(path,'setup/'+path.name)
        os.replace(tmp,dest)
        return dest
    finally:tmp.unlink(missing_ok=True)
