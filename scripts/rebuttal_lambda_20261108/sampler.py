"""Soft RePaint on a fixed IP, with independent reference-noise randomness."""
import torch


class LambdaSampler:
    def __init__(self, strength, seed=20261108):
        if not 0 <= strength <= 1:
            raise ValueError(strength)
        self.strength = float(strength)
        self.seed = seed
        self.generator = None
        self.audit = dict(calls=0, network_calls=0, endpoint_max_abs_error=None,
                          max_final_known_residual=0.)

    def sample_full(self, agent, obs_seq, mas_inpaint, mas_inpaint_mask):
        from utils import inpainting_utils as iu
        obs = iu._prepare_obs_for_agent(agent, dict(obs_seq))
        b = obs['state'].shape[0]
        device = obs['state'].device
        known, mask = iu.build_inpaint_mas_mask(
            mas_inpaint.to(device=device,dtype=obs['state'].dtype),
            mas_inpaint_mask.to(device=device,dtype=obs['state'].dtype),
            agent.obs_horizon,agent.pred_horizon,agent.act_dim)
        cond = agent.obs_conditioning(obs, eval_mode=True)
        cond = agent.prepare_noise_condition(cond)
        sample = torch.randn((b,agent.pred_horizon,agent.act_dim),device=device)
        timesteps = list(agent.noise_scheduler.timesteps)
        if [int(t) for t in timesteps] != list(range(len(timesteps)-1,-1,-1)):
            raise ValueError('This endpoint-matched experiment requires native full DDPM steps')
        active = self.strength > 0 and bool(mask.any())
        for k in timesteps:
            t = int(k)
            ts = torch.full((b,),t,dtype=torch.long,device=device)
            pred = agent.noise_pred_net(sample,ts,cond)
            proposal = agent.noise_scheduler.step(model_output=pred,timestep=k,sample=sample).prev_sample
            self.audit['network_calls'] += 1
            if active:
                if t > 0:
                    eps = torch.randn(known.shape,device=device,dtype=known.dtype,generator=self.generator)
                    target = agent.noise_scheduler.add_noise(known,eps,torch.full_like(ts,t-1))
                else:
                    target = known
                # Convex form preserves the native hard-overwrite endpoint exactly.
                weight = self.strength * mask
                sample = weight * target + (1-weight) * proposal
            else:
                sample = proposal
        if self.strength == 1 and bool(mask.any()):
            residual = float(((sample-known)*mask).abs().max())
            self.audit['max_final_known_residual'] = max(self.audit['max_final_known_residual'],residual)
            assert residual == 0
        start = agent.obs_horizon-1
        return iu._denormalize_action_seq(agent,sample[:,start:start+agent.act_horizon])

    def __call__(self, agent, obs_seq, mas_inpaint, mas_inpaint_mask,
                 jump_length=0, num_resample=0):
        from utils import inpainting_utils as iu
        assert jump_length == num_resample == 0
        device = obs_seq['state'].device
        if self.generator is None:
            self.generator = torch.Generator(device=device).manual_seed(self.seed)
        before = torch.cuda.get_rng_state(device)
        ref_before = self.generator.get_state()
        result = self.sample_full(agent,obs_seq,mas_inpaint,mas_inpaint_mask)
        if self.audit['calls'] == 0 and self.strength in (0,1):
            # Check the actual model endpoint while preserving all production RNG states.
            with torch.random.fork_rng(devices=[device]):
                torch.cuda.set_rng_state(before,device)
                if self.strength == 0:
                    native = agent.get_action(dict(obs_seq))
                else:
                    original = iu.overwrite_known_action
                    reference_rng = torch.Generator(device=device)
                    reference_rng.set_state(ref_before)
                    def independent_overwrite(a_unknown_t,action_known_0,action_mask,timestep,scheduler):
                        eps = torch.randn(action_known_0.shape,device=device,dtype=action_known_0.dtype,
                                          generator=reference_rng)
                        ts = torch.full((action_known_0.shape[0],),timestep,device=device,dtype=torch.long)
                        target = scheduler.add_noise(action_known_0,eps,ts)
                        return action_mask*target+(1-action_mask)*a_unknown_t
                    iu.overwrite_known_action = independent_overwrite
                    try:
                        native = iu.sample_inpaint_action_chunk(agent,dict(obs_seq),mas_inpaint,
                                                               mas_inpaint_mask,0,0)
                    finally:
                        iu.overwrite_known_action = original
                error = float((native-result).abs().max())
                self.audit['endpoint_max_abs_error'] = error
                if error > 1e-6:
                    raise ValueError(f'Endpoint mismatch: lambda={self.strength}, error={error}')
        self.audit['calls'] += 1
        return result
