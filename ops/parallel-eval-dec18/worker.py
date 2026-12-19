import sys
from lift import worker
step, mode = sys.argv[1].split(',')
assert mode in ('plain','repaint')
worker(int(step),mode)
