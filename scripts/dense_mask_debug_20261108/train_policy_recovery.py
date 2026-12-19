"""Original policy trainer with the corrected STPM module pinned for evaluation."""
import inspect
import json
import runpy
from pathlib import Path
from STPM.models.stpm_encoder import STPMEncoder, FrozenCLIPEncoder

here = Path(__file__).resolve().parent
encoder_file = Path(inspect.getfile(FrozenCLIPEncoder)).resolve()
assert encoder_file.is_relative_to(here / 'rescaled/STPM')
assert FrozenCLIPEncoder.encode_image.__defaults__ == (True,)
print('VERIFIED_STPM_PREPROCESSING ' + json.dumps({
    'encoder_file': str(encoder_file), 'do_rescale': True,
    'stpm_file': inspect.getfile(STPMEncoder)}), flush=True)
runpy.run_path(str(here.parent / 'maniskill_paper_suite_20261102/source/train_single_recovery.py'), run_name='__main__')
