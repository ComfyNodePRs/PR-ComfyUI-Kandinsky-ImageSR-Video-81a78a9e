"""User-facing controls; old production node and saved widget order remain intact."""
import math
import torch
import torch.nn.functional as F
from . import hardware
from .production import KandinskyImageSRProduction
from .production_geometry import TARGET_POLICIES

HEIGHTS=('480p','720p','1080p','1440p','2160p (4K)','3456p (6K)','4320p (8K)','Custom')
OVERLAPS={'Efficient':.03125,'Balanced (default)':.0625,'Conservative':.125}
SIZES=('Based on upscale factor','Specified output height')
LEGACY_SIZES={'Natural upscale resolution':SIZES[0],'Target resolution':SIZES[1]}
FPS_PRESETS={'10':10.,'15':15.,'16':16.,'23.976':24000/1001,'24':24.,'25':25.,'29.97':30000/1001,'30':30.,'48':48.,'50':50.,'59.94':60000/1001,'60':60.}
FPS_MODES=('Source',*FPS_PRESETS,'Custom')
AUTO='Automatic (recommended)'
COMPAT='Compatibility mode'

CONTROL_TOOLTIPS={
    'model': 'Connect the Kandinsky ImageSR model from LVNodes. The accelerated backend is qualified for supported model and hardware combinations.',
    'vae': 'Connect the matching Kandinsky VAE using a direct VAELoader for native acceleration.',
    'image': 'Input RGB frames from a video loader or image batch. Use VHS Meta Batch for long videos to limit memory use.',
    'fps_mode': 'Source follows the loaded video FPS. Presets or Custom change playback speed and audio pitch, not the number of frames. No frame interpolation.',
    'custom_fps': 'Playback frames per second when Custom is selected. Higher values speed up playback; lower values slow it down. Audio is retimed and pitch changes.',
    'upscale_by': '1x enhances detail at the original resolution (native uses 2x processing then downsamples). 2x and 4x multiply both dimensions; larger outputs usually require more processing.',
    'output_size': 'Based on upscale factor multiplies the input dimensions. Specified output height preserves aspect ratio and chooses model conditioning automatically.',
    'target_height': 'Choose an output height preset, or Custom to enter an exact height. Width follows the source aspect ratio. Higher resolutions generally cost more time and memory.',
    'custom_height': 'Exact output height in pixels. Width is calculated from the source aspect ratio. Larger targets may require more tiles and memory.',
    'creativity': 'Controls how freely the model reconstructs detail (0-8). Lower values favor source fidelity; higher values may add detail but also invent textures. Start at 4.',
    'overlap_preset': 'Efficient (3.125%) reduces overlap work; Balanced (6.25%) is the tested default; Conservative (12.5%) may help visible tile seams but can increase tile count and runtime. Custom accepts an exact fraction.',
    'custom_overlap': 'Fraction of tile overlap, from 0 to 0.5. For example, 0.0625 means 6.25%. Increasing overlap may reduce seams but can add work.',
    'acceleration': 'Automatic uses qualified native acceleration when supported, otherwise a compatible renderer. Compatibility mode uses the portable renderer and can be substantially slower. Choose it for troubleshooting or unsupported native setups.',
    'allow_dependency_setup': 'Allow verified acceleration dependencies to be downloaded into an isolated local cache. Local only disables these downloads; existing compatible dependencies can still be reused.',
    'audio': 'Optional source audio. Source FPS preserves playback timing; changing FPS retimes audio and changes pitch.',
    'meta_batch': 'Connect VHS Batch Manager for long videos. Smaller batches reduce host RAM usage; larger batches may reduce batch overhead. Start with 16 frames.',
    'video_info': 'Connect video_info from the VHS loader for Source FPS and source timing.',
    'target_policy': 'Balanced uses native-scale supersampling only when it does not add padded tiles. Maximum quality permits additional tiles for supersampling and may improve consistency, but can be much slower (about 2x time in one 720p-to-4K test). Native backend only.',
}
from . import universal_decoder as ud
DECODER_PRECISION_TOOLTIP='FP8 (Fast, default) uses the calibrated quantized decoder. FP16 (High precision) avoids FP8 decoder quantization and can reduce banding in smooth gradients, dark scenes and skin tones. Other acceleration remains active. Prior tests suggest roughly 7-8% longer overall processing time with FP16; actual impact varies. The alternate engine is built on first use and cached.'

CONTROL_TOOLTIPS['decoder_precision']=DECODER_PRECISION_TOOLTIP+' Applies only to native acceleration.'

def with_control_tooltips(schema):
    """Attach native ComfyUI input metadata without changing defaults or widget order."""
    for group in ("required", "optional"):
        for name, spec in schema.get(group, {}).items():
            tooltip=CONTROL_TOOLTIPS.get(name)
            if tooltip:
                options=dict(spec[1]) if len(spec)>1 else {}
                options["tooltip"]=tooltip
                schema[group][name]=(spec[0], options)
    return schema

def resolve_controls(size,output_height,custom_height,preset,custom_overlap,acceleration,allow_downloads):
    size=LEGACY_SIZES.get(size,size)
    if size not in SIZES or output_height not in HEIGHTS or acceleration not in (AUTO,COMPAT):raise ValueError('Invalid production controls')
    height=int(custom_height if output_height=='Custom' else output_height.split('p',1)[0]) if size==SIZES[1] else 0
    if size==SIZES[1] and not 1<=height<=16384:raise ValueError('Invalid target height')
    overlap=float(custom_overlap if preset=='Custom' else OVERLAPS[preset])
    if not math.isfinite(overlap) or not 0<=overlap<=.5:raise ValueError('Invalid tile overlap')
    mode='Native scale' if size==SIZES[0] else 'Direct target'
    backend=hardware.STANDARD if acceleration==COMPAT else hardware.DOWNLOAD if allow_downloads else hardware.AUTO
    return mode,height,overlap,backend

def target_conditioning(source_height,target_height):
    """Direct target: preserve accepted 3x->4 conditioning; no oversized canvas."""
    if source_height<=0 or target_height<=0:raise ValueError('Invalid conditioning geometry')
    if target_height<=source_height:return 1
    return 2 if 2*target_height<=5*source_height else 4

def checkpoint_from_prompt(prompt,uid):
    try:
        link=prompt[str(uid)]['inputs']['vae']
        loader=prompt[str(link[0])]
        if link[1]==0 and loader['class_type']=='VAELoader' and isinstance(loader['inputs']['vae_name'],str):return loader['inputs']['vae_name']
    except (TypeError,KeyError,IndexError):pass
    return None

def retime_audio(audio,source_fps,playback_fps):
    # Output rate stays conventional; resample duration to match changed playback speed.
    # Pitch changes intentionally (not frame interpolation or pitch-preserving tempo).
    wave=audio['waveform']
    n=wave.shape[-1]
    if not n:return audio
    size=max(1,round(n*source_fps/playback_fps))
    if size==n:return audio
    # Bound output to a reasonable size; do not silently drop audio on invalid settings.
    if size>audio['sample_rate']*60*60*12:raise ValueError('Custom FPS would produce over 12 hours of audio')
    flat=wave.reshape(1,-1,n).float()
    out=F.interpolate(flat,size=size,mode='linear',align_corners=False).reshape(*wave.shape[:-1],size)
    return dict(audio,waveform=out)

class KandinskyImageSRUniversal(KandinskyImageSRProduction):
    DESCRIPTION='One workflow. Source FPS follows loaded video; custom FPS changes playback speed and audio pitch (no interpolation). Target height preserves aspect ratio; conditioning is automatic in specified-height mode. Target processing balances native-scale supersampling against padded tile count; Maximum quality permits additional tiles. Native same-resolution detailing uses internal 2x enhancement and area downsampling. Automatic can download verified acceleration dependencies into an isolated cache only when enabled.'
    @classmethod
    def INPUT_TYPES(cls):
        return with_control_tooltips({'required':{'model':('KANDINSKY_SR',),'vae':('VAE',),'image':('IMAGE',),'fps_mode':(list(FPS_MODES),),'custom_fps':('FLOAT',{'default':30.,'min':.001,'max':1000.,'step':.001}),'upscale_by':([1,2,4],{'default':4}),'output_size':(list(SIZES),),'target_height':(list(HEIGHTS),{'default':'2160p (4K)'}),'custom_height':('INT',{'default':2160,'min':1,'max':16384}),'creativity':('INT',{'default':4,'min':0,'max':8}),'overlap_preset':([*OVERLAPS,'Custom'],{'default':'Balanced (default)'}),'custom_overlap':('FLOAT',{'default':.0625,'min':0.,'max':.5,'step':.001,'round':False}),'acceleration':([AUTO,COMPAT],),'allow_dependency_setup':('BOOLEAN',{'default':True,'label_on':'Allow trusted downloads','label_off':'Local only'})},'optional':{'audio':('AUDIO',),'meta_batch':('VHS_BatchManager',),'video_info':('VHS_VIDEOINFO',),'target_policy':(list(TARGET_POLICIES),{'default':TARGET_POLICIES[0]}),'decoder_precision':(list(ud.PRECISIONS),{'default':ud.FP8})},'hidden':{'prompt':'PROMPT','unique_id':'UNIQUE_ID'}})
    def upscale(self,model,vae,image,fps_mode='Source',custom_fps=30.,upscale_by=4,output_size=SIZES[0],target_height='2160p (4K)',custom_height=2160,creativity=4,overlap_preset='Balanced (default)',custom_overlap=.0625,acceleration=AUTO,allow_dependency_setup=True,audio=None,meta_batch=None,video_info=None,prompt=None,unique_id=None,target_policy=TARGET_POLICIES[0],decoder_precision=ud.FP8):
        if fps_mode not in FPS_MODES:raise ValueError('Invalid FPS mode')
        if fps_mode=='Source' and (video_info is None or 'loaded_fps' not in video_info):raise ValueError('Connect video_info for Source FPS, or select Custom FPS')
        mode,height,overlap,backend=resolve_controls(output_size,target_height,custom_height,overlap_preset,custom_overlap,acceleration,allow_dependency_setup)
        if mode=='Direct target':
            upscale_by=target_conditioning(int(image.shape[1]),height)
        checkpoint=checkpoint_from_prompt(prompt,unique_id)
        # Non-checkpoint VAE is still usable through portable compatibility mode.
        if checkpoint is None and backend!=hardware.STANDARD:
            from . import video as v
            v.log('WARNING: VAE checkpoint could not be inferred; using compatibility mode. Connect a direct VAELoader to enable native acceleration.')
            backend=hardware.STANDARD
        return super().upscale(model,vae,image,checkpoint,FPS_PRESETS.get(fps_mode,custom_fps),audio=audio,meta_batch=meta_batch,video_info=video_info,prompt=prompt,unique_id=unique_id,upscale_by=upscale_by,creativity=creativity,overlap=overlap,size_mode=mode,output_width=0,output_height=height,acceleration=backend,playback_override=fps_mode!='Source',strict_native=True,target_policy=target_policy,decoder_precision=decoder_precision)
