import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import final_eval


class FrozenEvaluation(unittest.TestCase):
    def test_runtime_override_is_task_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);scripts=base/'scripts';runtime=scripts/'runtimes/force_optional_v1'
            runtime.mkdir(parents=True);(runtime/'evaluate.py').write_text('isolated')
            affected=base/'close_box';affected.mkdir();other=base/'open_drawer';other.mkdir()
            (affected/'RUNTIME.json').write_text(json.dumps(dict(runtime_id='force_optional_v1')))
            self.assertEqual(final_eval.evaluation_runtime(affected,scripts),runtime)
            self.assertEqual(final_eval.evaluation_runtime(other,scripts),scripts)

    def test_runtime_change_cannot_silently_reuse_frozen_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);scripts=base/'scripts';scripts.mkdir();work=base/'tasks/close_box'
            (work/'policy').mkdir(parents=True)
            for name in ('evaluate.py','cached_reset.py','scene_snapshot.py','environment.py','geometry.py',
                         'model.py','attempt_log.py','rotation_continuity.py','run_sim.sh'):
                (scripts/name).write_text('frozen source')
            for variant in ('random','specific'):
                ck=work/'policy'/f'{variant}.pt';ck.write_bytes(variant.encode())
                summary=work/'evaluation'/f'val_{variant}'/'summary.json';summary.parent.mkdir(parents=True)
                summary.write_text(json.dumps(dict(episodes=20,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())))
            with patch.object(final_eval,'BASE',base),patch.object(final_eval,'SCRIPTS',scripts),\
                 patch.object(final_eval,'run') as run,patch('sys.argv',['final_eval','--task','close_box']):
                final_eval.main();self.assertEqual(run.call_count,3)
                self.assertTrue((work/'frozen_runtime/cached_reset.py').exists())
                (scripts/'cached_reset.py').write_text('changed reset behavior')
                with self.assertRaisesRegex(ValueError,'Frozen final protocol differs'):final_eval.main()
                self.assertEqual(run.call_count,3)


if __name__=='__main__':unittest.main()
