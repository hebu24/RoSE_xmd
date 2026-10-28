from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper as Original

def ordered(value):
    if isinstance(value, dict):
        return {key: ordered(value[key]) for key in sorted(value)}
    return value

class FlattenRGBDObservationWrapper(Original):
    """Match the sorted Gym Dict schema used by offline training observations."""
    def observation(self, observation):
        observation = dict(observation)
        for key in ('agent', 'extra'):
            if key in observation: observation[key] = ordered(observation[key])
        return super().observation(observation)
