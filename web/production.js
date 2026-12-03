import { app } from '../../scripts/app.js';

// Retain all widgets and their serialization order; hide only presentation.
// A connected/converted widget is left visible rather than breaking a graph link.
app.registerExtension({
    name: 'Kandinsky.ImageSR.UniversalControls',
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== 'KandinskyImageSRUniversal') return;
        const created = nodeType.prototype.onNodeCreated;
        const configured = nodeType.prototype.onConfigure;
        function refresh(node) {
            const get = name => node.widgets?.find(w => w.name === name);
            const value = name => get(name)?.value;
            const target = ['Specified output height','Target resolution'].includes(value('output_size'));
            const show = {
                custom_fps: value('fps_mode') === 'Custom',
                upscale_by: !target,
                target_height: target,
                target_policy: target && value('acceleration') === 'Automatic (recommended)',
                custom_height: target && value('target_height') === 'Custom',
                custom_overlap: value('overlap_preset') === 'Custom',
                allow_dependency_setup: value('acceleration') === 'Automatic (recommended)',
                decoder_precision: value('acceleration') === 'Automatic (recommended)',
            };
            for (const [name, visible] of Object.entries(show)) {
                const w = get(name);
                if (!w || node.inputs?.some(i => i.name === name && i.link != null)) continue;
                if (!w._ksrOriginal) w._ksrOriginal = {type: w.type, computeSize: w.computeSize};
                if (visible) {
                    w.type = w._ksrOriginal.type;
                    w.computeSize = w._ksrOriginal.computeSize;
                } else {
                    w.type = 'hidden';
                    w.computeSize = () => [0, -4];
                }
            }
            if (node.computeSize && node.setSize) {
                const size = node.computeSize();
                node.setSize([Math.max(node.size?.[0] || 0, size[0]), size[1]]);
            }
            node.setDirtyCanvas?.(true, true);
        }
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            const labels = {fps_mode:'Frame rate',custom_fps:'Custom FPS',upscale_by:'Upscale factor',output_size:'Output resolution',target_height:'Output height',target_policy:'Target processing',custom_height:'Custom output height (px)',creativity:'Creativity',overlap_preset:'Upscale tile overlap (relative)',custom_overlap:'Custom overlap (fraction)',acceleration:'Acceleration',allow_dependency_setup:'Automatic dependency setup',decoder_precision:'Decoder precision'};
            for (const w of this.widgets || []) if (labels[w.name]) w.label = labels[w.name];
            for (const name of ['fps_mode', 'output_size', 'target_height', 'overlap_preset', 'acceleration']) {
                const w = this.widgets?.find(w => w.name === name);
                if (!w) continue;
                const original = w.callback;
                const node = this;
                w.callback = function (...a) {const r = original?.apply(this, a); refresh(node); return r;};
            }
            refresh(this);
            return result;
        };
        nodeType.prototype.onConfigure = function (...args) {
            const r = configured?.apply(this, args);
            // Defer to the next microtask so restored widget values are available.
            queueMicrotask(() => {
                const w=this.widgets?.find(w => w.name==='output_size');
                if(w?.value==='Target resolution') w.value='Specified output height';
                if(w?.value==='Natural upscale resolution') w.value='Based on upscale factor';
                refresh(this);
            });
            return r;
        };
    }
});
