"""Real-model checks for caching, conditioning and continuous RF sampling."""
import argparse
import json
import time
from pathlib import Path
import bootstrap
import h5py
import numpy as np
import torch
from data import RGBDDataset,collate
from policy import HamsterFlowActor
from modeling.encoder.text.clip import ClipTokenizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(17)
    ds=RGBDDataset(a.data,a.features);model=HamsterFlowActor().cuda().eval()
    model.workspace_normalizer.data.copy_(torch.from_numpy(ds.bounds).cuda())
    with h5py.File(ds.paths[0]) as f:
        rgb=f['rgb'][0];pcd=f['pcd'][0];instruction=f.attrs['instruction']
    rgb=torch.from_numpy(np.stack((rgb[...,:3],rgb[...,3:]),0).transpose(0,3,1,2)[None]).cuda().float()/255
    pcd=torch.from_numpy(pcd.transpose(0,3,1,2)[None]).cuda()
    with h5py.File(a.features/ds.paths[0].name) as f:
        features={k:torch.from_numpy(f[k][0:1].astype(np.float32)).cuda() for k in ('res3','res4','res5')}
        language=torch.from_numpy(f['language'][:][None]).cuda()
    with torch.no_grad():
        raw=model.encoder.encode_clip(rgb,None,pcd,ClipTokenizer()([instruction]).cuda())
        cached=model.encoder.encode_clip(features,None,pcd,language)
        error=float((raw[0]-cached[0]).abs().max())
        assert error<.01,(error,'Frozen feature mismatch')
    row=collate([ds[1],ds[2]])
    x={k:v.cuda() for k,v in row.pop('features').items()};row={k:v.cuda() for k,v in row.items()}
    model.train();loss=model(row['action'],None,x,None,row['pcd'],row['language'],row['proprio'],guidance=(row['xyz'],row['colors']))
    loss.backward();path_grad=float(model.encoder.trajectory_color_encoder.weight.grad.abs().sum())
    assert path_grad>0 and np.isfinite(path_grad)
    assert all(p.grad is None for p in model.encoder.backbone.parameters())
    model.eval();model.encoder.guidance=(row['xyz'],row['colors'])
    with torch.no_grad():
        fixed=model.encode_inputs(x,None,row['pcd'],row['language'],row['proprio'])
        assert torch.equal(fixed[-1][:,-32:],row['xyz'])
        model.encoder.guidance=None
        times=[];original=model.policy_forward_pass
        def record_time(trajectory,timestep,fixed_inputs):
            times.append(float(timestep[0]));return original(trajectory,timestep,fixed_inputs)
        model.policy_forward_pass=record_time
        sampled=model(None,torch.zeros((2,20,1),device='cuda',dtype=torch.bool),x,None,row['pcd'],row['language'],row['proprio'],
                      guidance=(row['xyz'],row['colors']),run_inference=True)
        assert np.allclose(times,[1.,.8,.6,.4,.2]),times
        rf_times=list(times)
        assert torch.isfinite(sampled).all()
        assert torch.allclose(sampled[...,3:7].norm(dim=-1),torch.ones_like(sampled[...,0]),atol=1e-4)
        model.policy_forward_pass=original
    benchmarks=[];model.train()
    for batch in (8,16,32,64):
        rows=collate([ds[i] for i in range(batch)])
        feats={k:v.cuda() for k,v in rows.pop('features').items()};rows={k:v.cuda() for k,v in rows.items()}
        torch.cuda.reset_peak_memory_stats();times=[]
        for repeat in range(4):
            model.zero_grad(set_to_none=True);torch.cuda.synchronize();tic=time.time()
            loss=model(rows['action'],None,feats,None,rows['pcd'],rows['language'],rows['proprio'],guidance=(rows['xyz'],rows['colors']))
            loss.backward();torch.cuda.synchronize()
            if repeat:times.append(time.time()-tic)
        benchmarks.append(dict(microbatch=batch,effective64_seconds=float(np.mean(times))*64/batch,peak_gb=torch.cuda.max_memory_allocated()/1e9))
    result=dict(frozen_feature_max_error=error,path_gradient_sum=path_grad,continuous_rf_times=rf_times,
                all_path_points_retained=True,sampled_action_shape=list(sampled.shape),benchmarks=benchmarks)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
