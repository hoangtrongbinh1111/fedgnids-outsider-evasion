'''Wrapper: install cold-start trust (env COLD_*) then run rona_strat.py (usage identical).'''
import os, sys, runpy
sys.path.insert(0, os.path.abspath('Euler'))
from loaders import rona_hooks as RH
if os.environ.get('COLD_N0'):
    import cold_trust
    cold_trust.install(n0=float(os.environ['COLD_N0']), gamma=float(os.environ.get('COLD_GAMMA', '1')), mode=os.environ.get('COLD_MODE', 'a'))
sys.argv = ['rona_strat.py'] + sys.argv[1:]
runpy.run_path('Euler/rona_strat.py', run_name='__main__')
