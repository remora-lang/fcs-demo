"""Process / thread hierarchy of the running simulation, read from Linux /proc.

Used by web_teleop for the "Processes" view (GET /api/procs). Standard
library only. The tree is rooted at the process given by the
``STEREO_SIM_ROOT_PID`` environment variable (run_sim.sh exports its own PID),
so it covers Gazebo, the XRCE-DDS agent, PX4 SITL and the ROS 2 launch with
all its nodes. Without that variable it falls back to the topmost ancestor of
this process that is still a ``run_sim.sh``, else to the parent process.

CPU usage is the share of one core used since the previous snapshot (so it
can exceed 100 % for multi-threaded processes); the first snapshot reports
CPU as unknown.
"""

import os
import threading
import time

PROC = '/proc'
CLK_TCK = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
PAGE_KB = (os.sysconf('SC_PAGE_SIZE') // 1024) if hasattr(os, 'sysconf') else 4
INTERPRETERS = ('python', 'ruby', 'bash', 'sh', 'perl', 'dash')

_lock = threading.Lock()
_prev = {}          # (pid, tid) -> cpu ticks at the previous snapshot
_prev_time = None   # monotonic time of the previous snapshot


def available():
    return os.path.isdir(os.path.join(PROC, 'self', 'task'))


def _read(path, mode='r'):
    try:
        with open(path, mode) as f:
            return f.read()
    except OSError:  # the process / thread exited meanwhile, or no permission
        return None


def _stat(path):
    """Parse /proc/<pid>[/task/<tid>]/stat -> (comm, state, ppid, cpu_ticks, rss_kb)."""
    s = _read(path)
    if not s:
        return None
    # comm is in parentheses and may itself contain spaces and parentheses.
    lp, rp = s.find('('), s.rfind(')')
    comm = s[lp + 1:rp]
    f = s[rp + 2:].split()
    # f[0] = state (field 3), f[1] = ppid, f[11] = utime, f[12] = stime, f[21] = rss pages
    return comm, f[0], int(f[1]), int(f[11]) + int(f[12]), int(f[21]) * PAGE_KB


def _cmdline(pid):
    raw = _read(os.path.join(PROC, str(pid), 'cmdline'), 'rb')
    if not raw:
        return []
    return [a.decode(errors='replace') for a in raw.rstrip(b'\0').split(b'\0')]


def _label(comm, argv):
    """Short, readable name: the script for interpreters (python3 .../slam -> slam)."""
    if not argv:
        return comm
    if len(argv) == 1 and ' ' in argv[0]:
        argv = argv[0].split()  # rewritten title, e.g. ruby's "gz sim -r -s ..."
    name, args = os.path.basename(argv[0]), argv[1:]
    if name.startswith(INTERPRETERS):
        while args and args[0].startswith('-'):
            if args[0] in ('-m', '-c'):
                return args[1] if args[0] == '-m' and len(args) > 1 else name
            args = args[1:]
        if args:
            name, args = os.path.basename(args[0]), args[1:]
    # e.g. "ros2 launch", "gz sim": keep the sub-command.
    if name in ('ros2', 'gz') and args and not args[0].startswith('-'):
        name += ' ' + args[0]
    return name


def _all_pids():
    return [int(d) for d in os.listdir(PROC) if d.isdigit()]


def _default_root():
    env = os.environ.get('STEREO_SIM_ROOT_PID', '')
    if env.isdigit() and os.path.isdir(os.path.join(PROC, env)):
        return int(env)
    # Topmost ancestor whose command line mentions run_sim.sh.
    root, pid = None, os.getpid()
    while pid > 1:
        st = _stat(os.path.join(PROC, str(pid), 'stat'))
        if st is None:
            break
        if any('run_sim.sh' in a for a in _cmdline(pid)):
            root = pid
        pid = st[2]
    return root or os.getppid()


def snapshot(root=None):
    """Return the process tree below ``root`` as nested dicts, with each process's threads."""
    global _prev_time
    if not available():
        return {'error': '/proc is not available (not running on Linux?)'}
    root = root or _default_root()
    now = time.monotonic()
    procs = {}
    for pid in _all_pids():
        st = _stat(os.path.join(PROC, str(pid), 'stat'))
        if st is not None:
            procs[pid] = st
    children = {}
    for pid, st in procs.items():
        children.setdefault(st[2], []).append(pid)

    with _lock:
        dt = (now - _prev_time) if _prev_time is not None else None
        seen = {}

        def cpu(key, ticks):
            seen[key] = ticks
            old = _prev.get(key)
            if dt is None or dt <= 0 or old is None:
                return None
            return round(100.0 * (ticks - old) / CLK_TCK / dt, 1)

        def build(pid, depth=0):
            comm, state, ppid, ticks, rss = procs[pid]
            argv = _cmdline(pid)
            threads = []
            task_dir = os.path.join(PROC, str(pid), 'task')
            try:
                tids = sorted(int(t) for t in os.listdir(task_dir) if t.isdigit())
            except OSError:
                tids = []
            for tid in tids:
                ts = _stat(os.path.join(task_dir, str(tid), 'stat'))
                if ts is None:
                    continue
                threads.append({'tid': tid, 'name': ts[0], 'state': ts[1], 'cpu': cpu((pid, tid), ts[3])})
            node = {
                'pid': pid, 'ppid': ppid, 'name': _label(comm, argv), 'comm': comm,
                'cmd': ' '.join(argv) or f'[{comm}]', 'state': state, 'rss_kb': rss,
                'cpu': cpu((pid, None), ticks), 'threads': threads, 'children': [],
            }
            if depth < 32:  # guard against cycles (pid reuse while reading)
                node['children'] = [build(c, depth + 1) for c in sorted(children.get(pid, [])) if c != pid]
            return node

        if root not in procs:
            return {'error': f'root process {root} not found'}
        tree = build(root)
        _prev.clear()
        _prev.update(seen)
        _prev_time = now

    def totals(n):
        p, t = 1, len(n['threads'])
        for c in n['children']:
            cp, ct = totals(c)
            p, t = p + cp, t + ct
        return p, t

    n_procs, n_threads = totals(tree)
    return {'root': root, 'processes': n_procs, 'threads': n_threads, 'cpus': os.cpu_count(),
            'interval': round(dt, 2) if dt else None, 'tree': tree}


if __name__ == '__main__':  # e.g. python3 -m fcs_stereo.proc_tree [root_pid]
    import json
    import sys
    r = int(sys.argv[1]) if len(sys.argv) > 1 else None
    snapshot(r)
    time.sleep(0.5)
    print(json.dumps(snapshot(r), indent=1))
