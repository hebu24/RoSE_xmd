"""Keep Gymnasium compatibility changes local to this experiment."""
import gymnasium as gym

def forwarded(self, name):
    if name.startswith('_'):
        raise AttributeError(name)
    return getattr(self.env, name)

gym.Wrapper.__getattr__ = forwarded

from mani_skill.trajectory.replay_trajectory import main, parse_args

if __name__ == '__main__':
    main(parse_args())
