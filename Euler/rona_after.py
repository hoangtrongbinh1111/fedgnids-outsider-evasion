'''
Run a script once the files it reads exist (for a CPU queue lane that replays plans written by a
GPU lane).
    python Euler/rona_after.py <file> [<file> ...] -- <script.py> <script args...>
Polls every 60 s, then runs the script as __main__ with the given arguments.
'''
import os
import runpy
import sys
import time

if __name__ == '__main__':
    i = sys.argv.index('--')
    need, cmd = sys.argv[1:i], sys.argv[i + 1:]
    while not all(os.path.exists(f) for f in need):
        time.sleep(60)
    sys.argv = cmd
    sys.path.insert(0, os.path.dirname(os.path.abspath(cmd[0])))
    runpy.run_path(cmd[0], run_name='__main__')
