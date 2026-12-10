"""Use the isolated corrected STPM encoder, with an explicit import assertion."""
import inspect
import json
import runpy
from pathlib import Path

from STPM.models.stpm_encoder import STPMEncoder, FrozenCLIPEncoder

expected = Path(__file__).resolve().parent / 'rescaled/STPM'
encoder_file = Path(inspect.getfile(FrozenCLIPEncoder)).resolve()
assert encoder_file.is_relative_to(expected)
assert FrozenCLIPEncoder.encode_image.__defaults__ == (True,)
print('VERIFIED_STPM_PREPROCESSING ' + json.dumps({
    'encoder_file': str(encoder_file), 'do_rescale': True,
    'stpm_file': inspect.getfile(STPMEncoder)}), flush=True)
runpy.run_path(str(Path(__file__).with_name('eval_only.py')), run_name='__main__')
