"""RoSE IP backbone, reused verbatim; Colosseum observation/action adapter."""
import sys
from pathlib import Path
import torch
from torch import nn
from diffusers import DDPMScheduler, DDIMScheduler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/maniskill_paper_suite_20261102/dependencies'))
from models.plain_conv import PlainConv
from models.mas_conv2d import MasConv
from models.modeling_ditdp import DiTNoiseNet


class ColosseumIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = PlainConv(in_channels=6, out_dim=256, pool_feature_map=True)
        self.mas_long_window_encoder = MasConv(in_channels=2, out_dim=128)
        self.noise_pred_net = DiTNoiseNet(ac_dim=7, ac_chunk=16, obs_dim=256+14+128,
                                         time_dim=64, hidden_dim=512, num_blocks=6, dim_feedforward=2048, use_mask=False)
        self.scheduler = DDPMScheduler(num_train_timesteps=100, beta_schedule='squaredcos_cap_v2', clip_sample=True, prediction_type='epsilon')
        self.register_buffer('action_low', torch.zeros(7)); self.register_buffer('action_high', torch.ones(7))
        self.register_buffer('state_low', torch.zeros(14)); self.register_buffer('state_high', torch.ones(14))

    def condition(self, rgb, state, window):
        b, t = rgb.shape[:2]
        visual = self.visual_encoder(rgb.flatten(0,1).float()/255).reshape(b,t,-1)
        ref = self.mas_long_window_encoder(window.flatten(0,1)).reshape(b,t,-1)
        state = 2*(state-self.state_low)/(self.state_high-self.state_low).clamp_min(1e-5)-1
        return torch.cat([visual, state, ref], dim=-1)

    def loss(self, rgb, state, window, actions):
        cond = self.condition(rgb,state,window)
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0,100,(len(actions),),device=actions.device)
        noisy = self.scheduler.add_noise(actions, noise, timesteps)
        prediction = self.noise_pred_net(noisy,timesteps,cond)
        return (prediction.float()-noise.float()).square().mean()

    @torch.inference_mode()
    def sample(self,rgb,state,window,steps=20):
        cond = self.condition(rgb,state,window)
        scheduler = DDIMScheduler.from_config(self.scheduler.config)
        scheduler.set_timesteps(steps,device=state.device)
        x = torch.randn((len(state),16,7),device=state.device)
        for t in scheduler.timesteps:
            ts = t.expand(len(state))
            x = scheduler.step(self.noise_pred_net(x,ts,cond),t,x).prev_sample
        return (x+1)/2*(self.action_high-self.action_low)+self.action_low
