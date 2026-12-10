"""Cache only frozen CLIP features. Trainable FPN/attention remain online."""
import argparse
import hashlib
import json
from pathlib import Path
import bootstrap
import h5py
import numpy as np
import torch
from modeling.encoder.vision.clip import load_clip
from modeling.encoder.text.clip import ClipTextEncoder,ClipTokenizer

torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',type=int,default=16)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    visual,normalize=load_clip();visual=visual.float().cuda().eval();normalize=normalize.cuda()
    text=ClipTextEncoder().cuda().eval();tokenizer=ClipTokenizer()
    for path in sorted(a.data.glob('*.h5')):
        digest=hashlib.sha256(path.read_bytes()).hexdigest();dest=a.output/path.name
        if dest.exists():
            with h5py.File(dest) as f:
                if f.attrs['input_sha256']!=digest:raise RuntimeError('Feature/source mismatch')
                if f.attrs.get('cache_version','')!='fp32_no_tf32_then_fp16_v2':raise RuntimeError('Feature precision mismatch')
            continue
        tmp=dest.with_suffix('.tmp')
        with h5py.File(path) as source,h5py.File(tmp,'w') as f,torch.inference_mode():
            n=len(source['rgb']);instruction=str(source.attrs['instruction'])
            embedding=text(tokenizer([instruction]).cuda())[0].cpu().numpy()
            f.create_dataset('language',data=embedding)
            for start in range(0,n,a.batch):
                rgb=source['rgb'][start:start+a.batch]
                rgb=np.stack((rgb[...,:3],rgb[...,3:]),1).transpose(0,1,4,2,3)
                x=torch.from_numpy(rgb).cuda().float().flatten(0,1)/255
                out=visual(normalize(x))
                for name in ('res3','res4','res5'):
                    value=out[name].unflatten(0,(-1,2)).half().cpu().numpy()
                    if name not in f:f.create_dataset(name,shape=(n,*value.shape[1:]),dtype='float16',chunks=(1,*value.shape[1:]),compression='lzf')
                    f[name][start:start+len(value)]=value
            f.attrs.update(input_sha256=digest,visual='OpenAI CLIP RN50',text='openai/clip-vit-base-patch32',frozen=True,
                           cache_version='fp32_no_tf32_then_fp16_v2')
        tmp.replace(dest);print(json.dumps(dict(file=path.name,frames=n)),flush=True)
    (a.output/'FEATURES_DONE.json').write_text(json.dumps(dict(demos=len(list(a.output.glob('*.h5'))))))


if __name__=='__main__':main()
