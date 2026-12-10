import json
from pathlib import Path
import tempfile
import unittest
from attempt_log import attempt_log, malformed_planner_output


class AttemptAccounting(unittest.TestCase):
    def test_infrastructure_error_retained_and_reraised(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'simulator unavailable'):
                with attempt_log(folder,20000,'closed_loop'):
                    raise RuntimeError('simulator unavailable')
            with attempt_log(folder,20000,'closed_loop'):
                pass
            records=[json.loads(line) for line in (folder/'attempts.jsonl').read_text().splitlines()]
            self.assertEqual([r['status'] for r in records],
                             ['started','infrastructure_error','started','completed'])
            self.assertEqual(list(folder.glob('20000*.json')),[])

    def test_parser_errors_are_distinct_from_prediction_errors(self):
        parser={}
        exec(compile('def parse(output):\n    return float(output)\n',
                     '/test/hamster3d/inference/postprocessing.py','exec'),parser)
        try:parser['parse']('bad model output')
        except ValueError as error:
            self.assertEqual(malformed_planner_output(error),(True,'bad model output'))
        try:raise ValueError('invalid tensor shape in prediction')
        except ValueError as error:
            self.assertEqual(malformed_planner_output(error),(False,None))
        self.assertEqual(malformed_planner_output(RuntimeError('CUDA out of memory')),(False,None))


if __name__=='__main__':unittest.main()
