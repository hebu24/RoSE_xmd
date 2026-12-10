"""Keep interrupted/infrastructure attempts separate from episode outcomes."""
from contextlib import contextmanager
import json
import time
import traceback


@contextmanager
def attempt_log(folder, seed, stage):
    path = folder / 'attempts.jsonl'
    def append(status, **extra):
        with path.open('a') as stream:
            stream.write(json.dumps(dict(seed=int(seed), stage=stage, time=time.time(),
                                         status=status, **extra)) + '\n')
    append('started')
    try:
        yield
    except Exception as error:
        append('infrastructure_error', error=repr(error), traceback=traceback.format_exc())
        raise
    else:
        append('completed')


def malformed_planner_output(error):
    """Only parser-origin errors qualify; model/input/runtime errors propagate."""
    if not isinstance(error, (ValueError, TypeError, IndexError, KeyError)):
        return False, None
    tb = error.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_filename.endswith('/hamster3d/inference/postprocessing.py'):
            return True, frame.f_locals.get('output')
        tb = tb.tb_next
    return False, None
