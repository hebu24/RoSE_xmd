"""Official 3DFA plus an explicit implementation of HAMSTER III-C.

The released HAMSTER repository contains no downstream implementation. Point
color projection is therefore a documented reproduction choice, not author code.
"""
import bootstrap
import torch
from torch import nn
from torch.nn import functional as F
import einops
from modeling.policy.denoise_actor_3d import DenoiseActor
from modeling.encoder.multimodal.encoder3d import Encoder

# Batch-size-dependent TF32 convolution rounding must not shift cached inputs.
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False


class GuidedEncoder(Encoder):
    def init_guidance(self, channels=144):
        self.modality_embedding = nn.Embedding(2, channels)
        self.trajectory_color_encoder = nn.Linear(3, channels)
        self.guidance = None

    def encode_clip(self, rgb3d, rgb2d, pcd, text):
        if not isinstance(rgb3d, dict):
            cameras=rgb3d.shape[1]
            with torch.no_grad():
                raw=self.backbone(self.normalize(rgb3d.flatten(0,1)))
                # Identical fp16 cache boundary in training and online inference.
                rgb3d={k:raw[k].half().unflatten(0,(-1,cameras)) for k in ('res3','res4','res5')}
        # Cached outputs of the unchanged frozen RN50. FPN remains trainable.
        features = {k:v.flatten(0,1).float() for k,v in rgb3d.items()}
        batch, cameras = pcd.shape[:2]
        first = features['res3']
        features = {'res1': first.new_zeros((len(first),64,1,1)),
                    'res2': first.new_zeros((len(first),256,1,1)), **features}
        feats = self.feature_pyramid(features)[self.output_level]
        height,width = feats.shape[-2:]
        feats = einops.rearrange(feats,'(b n) c h w -> b (n h w) c',n=cameras)
        language = text if text.is_floating_point() else self.text_encoder(text)
        language = self.instruction_encoder(language)
        feats = self.vl_attention(seq1=feats,seq2=language)[-1]
        points = F.interpolate(pcd.flatten(0,1),(height,width),mode='bilinear')
        points = einops.rearrange(points,'(b n) c h w -> b (n h w) c',n=cameras)
        return feats,None,points,language

    def forward(self, rgb3d, rgb2d, pcd, instruction, proprio):
        feats,_,points,language = self.encode_clip(rgb3d,rgb2d,pcd,instruction)
        feats = feats + self.modality_embedding.weight[0]
        if self.guidance is not None:
            xyz, colors = self.guidance
            if xyz.shape[:2] != colors.shape[:2] or xyz.shape[-1]!=3:
                raise ValueError('Invalid trajectory point/color shape')
            path = self.trajectory_color_encoder(colors) + self.modality_embedding.weight[1]
            context = torch.cat((feats,path),1)
            context_xyz = torch.cat((points,xyz),1)
            # Reserve space for ALL trajectory points; replace lowest-priority
            # scene points instead of dropping the trajectory during sampling.
            sampled, sampled_xyz = self.run_dps(feats,points)
            keep = sampled.shape[1] - xyz.shape[1]
            if keep<1: raise ValueError('Trajectory exceeds scene-token budget')
            sampled=torch.cat((sampled[:,:keep],path),1)
            sampled_xyz=torch.cat((sampled_xyz[:,:keep],xyz),1)
        else:
            context,context_xyz=feats,points
            sampled,sampled_xyz=self.run_dps(feats,points)
        proprio_feats=self.encode_proprio(proprio,context,context_xyz)
        language_xyz=proprio[:,-1:,:3].repeat(1,language.size(1),1)
        return context,context_xyz,None,None,language,language_xyz,proprio_feats,sampled,sampled_xyz


class HamsterFlowActor(DenoiseActor):
    def __init__(self):
        super().__init__(backbone='clip',finetune_backbone=False,finetune_text_encoder=False,
                         embedding_dim=144,num_attn_heads=8,nhist=3,nhand=1,
                         num_vis_instr_attn_layers=2,num_shared_attn_layers=4,
                         fps_subsampling_factor=4,rotation_format='quat_xyzw',
                         denoise_timesteps=5,denoise_model='rectified_flow',lv2_batch_size=1)
        self.encoder.__class__=GuidedEncoder
        self.encoder.init_guidance(144)

    def train(self,mode=True):
        super().train(mode)
        # Required for stable offline features: frozen BN statistics must not drift.
        self.encoder.backbone.eval();self.encoder.text_encoder.eval()
        return self

    def conditional_sample(self,trajectory,device,fixed_inputs):
        # Upstream casts RF times in (0,1) to long, collapsing almost all to zero.
        # Keep continuous RF times, matching the training scheduler.
        self.position_scheduler.set_timesteps(self.n_steps,device=device)
        self.rotation_scheduler.set_timesteps(self.n_steps,device=device)
        for index,t in enumerate(self.position_scheduler.timesteps):
            times=t.expand(len(trajectory))
            pred=self.policy_forward_pass(trajectory,times,fixed_inputs)[-1]
            xyz=self.position_scheduler.step(pred[...,:3],index,trajectory[...,:3]).prev_sample
            rot=self.rotation_scheduler.step(pred[...,3:-1],index,trajectory[...,3:]).prev_sample
            trajectory=torch.cat((xyz,rot),-1)
        return torch.cat((trajectory,pred[...,-1:]),-1)

    def compute_loss(self,gt_trajectory,rgb3d,rgb2d,pcd,instruction,proprio):
        # HAMSTER Eq.5 specifies squared flow error + gripper BCE. The public
        # standalone 3DFA code instead uses weighted L1; follow HAMSTER here.
        fixed=self.encode_inputs(rgb3d,rgb2d,pcd,instruction,proprio)
        openness=gt_trajectory[...,-1:]
        clean=self.normalize_pos(gt_trajectory[...,:-1])
        length,hands=clean.shape[1:3]
        clean=self.convert_rot(clean.flatten(1,2)).unflatten(1,(length,hands))
        noise=torch.randn_like(clean)
        times=self.position_scheduler.sample_noise_step(len(noise),noise.device)
        noisy=self.position_scheduler.add_noise(clean,noise,times)
        target=self.position_scheduler.prepare_target(noise,clean)
        predictions=self.policy_forward_pass(noisy,times,fixed)
        return sum(F.mse_loss(pred[...,:-1],target)+F.binary_cross_entropy_with_logits(pred[...,-1:],openness)
                   for pred in predictions)

    def forward(self,*args,guidance=None,**kwargs):
        self.encoder.guidance=guidance
        try: return super().forward(*args,**kwargs)
        finally: self.encoder.guidance=None

