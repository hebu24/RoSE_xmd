import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
from cached_reset import reset_to_cached_scene


class CachedReset(unittest.TestCase):
    def make_case(self,value):
        obs=SimpleNamespace(front_rgb=np.full((2,2,3),value,np.uint8),front_depth=np.ones((2,2)),
                            misc={'front_camera_intrinsics':np.eye(3),'front_camera_extrinsics':np.eye(4)})
        task=Mock();task.reset.return_value=([],obs);task._scene._attempts=0
        return Mock(),task

    def test_only_exact_cached_scene_is_returned(self):
        old=self.make_case(0);good=self.make_case(1)
        initial=dict(rgb=np.ones((2,2,3),np.uint8),depth=np.ones((2,2)),intrinsic=np.eye(3),extrinsic=np.eye(4))
        with tempfile.TemporaryDirectory() as tmp,patch('cached_reset.make_env',side_effect=[old,good]) as factory:
            log=Path(tmp)/'attempts.jsonl'
            env,task,_=reset_to_cached_scene('close_box',10004,'none',initial,log)
            self.assertIs(env,good[0]);old[0].shutdown.assert_called_once();good[0].shutdown.assert_not_called()
            self.assertEqual(factory.call_count,2)
            self.assertEqual([json.loads(s)['status'] for s in log.read_text().splitlines()],['scene_mismatch','matched'])
            old[1].step.assert_not_called();good[1].step.assert_not_called()

    def test_exhausted_initializations_raise_without_episode_outcome(self):
        old=self.make_case(0)
        initial=dict(rgb=np.ones((2,2,3),np.uint8),depth=np.ones((2,2)),intrinsic=np.eye(3),extrinsic=np.eye(4))
        with tempfile.TemporaryDirectory() as tmp,patch('cached_reset.make_env',return_value=old):
            log=Path(tmp)/'reset_attempts.jsonl'
            with self.assertRaisesRegex(RuntimeError,'episode remains pending'):
                reset_to_cached_scene('close_box',10004,'none',initial,log,max_attempts=2)
            self.assertEqual(old[0].shutdown.call_count,2)
            self.assertFalse(list(Path(tmp).glob('*.json')))


if __name__=='__main__':unittest.main()
