#!/usr/bin/env python3
"""Local page that shows the progress of the GWAS jobs on CSF3.
Usage: monitor_jobs.py [--array 27115234] [--collect 27115235] [--port 8765] [--no-open]
It listens on 127.0.0.1 only, uses the open SSH connection (never asks for a password) and only reads.
It queries CSF3 only while the page is open, at most once every 60 s."""
import argparse, json, os, subprocess, threading, time, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = argparse.ArgumentParser(); a.add_argument('--array', type=int, default=27115234); a.add_argument('--collect', type=int, default=27115235)
a.add_argument('--port', type=int, default=8765); a.add_argument('--host', default='csf'); a.add_argument('--no-open', action='store_true'); a = a.parse_args()
H = os.path.dirname(os.path.abspath(__file__)); EVERY = 60; NB, NC = 12, 22
lock = threading.Lock(); S = dict(data=None, error=None, tried=0.0)
sec = lambda t: sum(x * int(y) for x, y in zip((1, 60, 3600), reversed(t.split('-')[-1].split(':')))) + (86400 * int(t.split('-')[0]) if '-' in t else 0)
ep = lambda t: int(t) if t.isdigit() else None
def group(s):
    s = s.split()[0]
    return {'COMPLETED': 'done', 'RUNNING': 'run', 'COMPLETING': 'run', 'PENDING': 'wait', 'CONFIGURING': 'run', 'REQUEUED': 'wait', 'SUSPENDED': 'wait'}.get(s, 'bad')
def parse(t):
    d = dict(tasks={}, others=[], collect=None, reasons={}, start=None, nodes=dict(total=0, ok=0, room=0, free=0), ahead=None, queue=None)
    for l in t.splitlines():
        k, _, v = l.partition(' '); f = v.split('|')
        if k == '@now': d['now'] = int(v)
        elif k == '@files': d['files'] = int(v)
        elif k == '@start' and v.isdigit(): d['start'] = int(v)
        elif k == '@ahead': x = v.split(); d['ahead'] = None if x[0] == '-' else int(x[0]); d['queue'] = int(x[1])
        elif k == '@acct':
            j = dict(s=group(f[1]), raw=f[1], sec=sec(f[2]), start=ep(f[3]), end=ep(f[4]), node=f[5])
            if f[0] == str(a.collect): d['collect'] = j
            elif f[0].startswith(f'{a.array}_') and f[0].split('_')[1].isdigit(): d['tasks'][int(f[0].split('_')[1])] = j
        elif k == '@q':
            i = f[0]
            if i.startswith(f'{a.array}_') and i.split('_')[1].isdigit():
                n = int(i.split('_')[1]); g = group(f[1]); o = d['tasks'].get(n, {})
                d['tasks'][n] = dict(o, s=g, raw=f[1], sec=sec(f[2]), limit=sec(f[3] if f[3].count(':') else f[3] + ':00'), node=f[5] or o.get('node'))
                if g == 'wait': d['reasons'][f[4]] = d['reasons'].get(f[4], 0) + 1
            elif i != str(a.collect): d['others'].append(dict(id=i, name=f[6], part=f[7], raw=f[1], time=f[2], limit=f[3], reason=f[4]))
        elif k == '@node':
            u, idle = f[2].split('/')[0], int(f[2].split('/')[1]); n = d['nodes']; n['total'] += 1
            if f[1] in ('allocated', 'mixed', 'idle', 'completing'): n['ok'] += 1; n['room'] += idle > 0; n['free'] += idle
    return d
def refresh():
    with lock:
        if time.time() - S['tried'] < EVERY - 5: return
        S['tried'] = time.time()
        try:
            r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', a.host, f'bash -s {a.array} {a.collect}'], stdin=open(f'{H}/query.sh'), capture_output=True, text=True, timeout=60)
            if '@end' not in r.stdout: raise RuntimeError('sin conexión')
            d = parse(r.stdout)
            if not d['tasks']: raise RuntimeError('Slurm no devolvió datos')
            S.update(data=d, error=None)
        except subprocess.TimeoutExpired: S['error'] = 'CSF3 no respondió a tiempo'
        except Exception as e: S['error'] = str(e)
class W(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        if self.headers.get('Host') not in (f'127.0.0.1:{a.port}', f'localhost:{a.port}'): return self.send_error(403)
        p = self.path.split('?')[0]
        if p == '/': b, t = open(f'{H}/page.html', 'rb').read(), 'text/html; charset=utf-8'
        elif p == '/status':
            refresh(); b, t = json.dumps(dict(data=S['data'], error=S['error'], array=a.array, nb=NB, nc=NC)).encode(), 'application/json'
        elif p == '/ping': b, t = b'gwas-monitor', 'text/plain'
        else: return self.send_error(404)
        self.send_response(200); self.send_header('Content-Type', t); self.send_header('Content-Length', str(len(b))); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)
if __name__ == '__main__':
    U = f'http://127.0.0.1:{a.port}/'
    try: srv = ThreadingHTTPServer(('127.0.0.1', a.port), W)
    except OSError:
        try: ok = urllib.request.urlopen(U + 'ping', timeout=3).read() == b'gwas-monitor'
        except Exception: ok = False
        if not ok: raise SystemExit(f'El puerto {a.port} está ocupado por otro programa. Usa --port.')
        srv = None
    if not a.no_open: webbrowser.open(U)
    if srv: print('Monitor en', U, flush=True); srv.serve_forever()
