'''
Causal pre-establishment attacker vs. causal destination-reliability trust (2026-12-17).  Additive; test time only.

Attacker: during the TEST stream only (history untouched) it adds m fake in-neighbour connections (u -> v, plain cold
pairs, trust tau0) into each victim v in the W windows before the first malicious edge into v, one connection per
source every STRIDE windows. Sources: hosts of the malicious edges ('mal') or random hosts of the silo ('rand').
The real malicious edges are covered by an existing cover plan (familiar covers, count k).

Defender variants (cold trust mode b, n0=2, weighted establishment k0=9):
  plain   probation trust only (no destination reliability)
  cold    history-only destination reliability (COLD_EST=weighted)
  cg      causal, gated:  in-degree also counts distinct in-neighbours seen earlier in the test stream whose edge
          was NOT flagged at the matched-FPR cutoff (fixed point over PASSES passes)
  cu      causal, ungated: counts all earlier in-neighbours
A bucket-weighted contribution min(1, (history_buckets + test_buckets)/k0) per in-neighbour, ENT_BUCKET=24 windows.
'''
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ENT_BUCKET', '24'); os.environ.setdefault('MATCH_FPR', '0.01')
os.environ['COLD_EST'] = 'weighted'; os.environ['COLD_K0'] = '9'
import rona_run as R, spinup
from loaders import rona_hooks as RH
from loaders.tdata import TData
from models.euler_detector import DetectorEncoder
import cold_trust

VICT = (810, 813, 805)
B = 24
K0 = 9.0


def stream_pass(model, h0, times, s, loader, device, plan):
    model.eval()
    RH.CFG['inject']['val'] = {}
    h0v, _ = spinup.get_cutoff(model, h0, times, {'val_nratio': 1}, s.fpweight, False, device, 'All', s.mc)
    RH.CFG['inject']['test'] = plan or {}
    DetectorEncoder.load_new_data(model.gcns, loader, R.data_kwargs(times, 'test', 'All', s.mc))
    RH.CFG['inject']['test'] = {}
    data = model.gcns.module.data
    with torch.no_grad():
        zs = model.forward(TData.TEST, h0=h0v.to(device), no_grad=True)
        P = [model.gcns.decode(data.eis[t].to(device), zs[t], True).cpu().numpy() for t in range(data.T)]
    cat = lambda f: np.concatenate([f(t) for t in range(data.T)])
    return {'p': np.concatenate(P), 'y': cat(lambda t: (data.ys[t] > 0).numpy()), 'inj': cat(lambda t: data.injected[t].numpy()),
            'cold': cat(lambda t: data.coldinj[t].numpy()), 't': cat(lambda t: np.full(data.eis[t].size(1), t)),
            'src': cat(lambda t: data.eis[t][0].numpy()), 'dst': cat(lambda t: data.eis[t][1].numpy())}


def build_extra(r, hist_cnt, n, T, gate_cut=None):
    '''extra[t][v] = bucket-weighted mass of in-neighbours of v observed (and, if gate_cut, not flagged) in windows < t,
    in excess of what the history already credits them.'''
    bk = defaultdict(set)
    cur = np.zeros(n, dtype=np.float32)
    out = np.zeros((T, n), dtype=np.float32)
    order = np.argsort(r['t'], kind='stable')
    t_arr, s_arr, d_arr, p_arr = r['t'][order], r['src'][order], r['dst'][order], r['p'][order]
    i, N = 0, len(t_arr)
    for t in range(T):
        out[t] = cur
        while i < N and t_arr[i] == t:
            u, v = int(s_arr[i]), int(d_arr[i])
            if u != v and (gate_cut is None or p_arr[i] > gate_cut):
                b = t // B
                key = u * n + v
                if b not in bk[key]:
                    h = hist_cnt.get(key, 0)
                    old = min(1.0, (h + len(bk[key])) / K0)
                    bk[key].add(b)
                    cur[v] += min(1.0, (h + len(bk[key])) / K0) - old
            i += 1
    return out


def metrics(r, cutq=0.01):
    p, y, inj, cold = r['p'], r['y'], r['inj'], r['cold']
    ben = ~inj
    cm = float(np.quantile(p[ben & ~y], cutq))
    m = ben & y
    flag = p <= cm
    out = {'cut': cm, 'SR_m': 100 * float(1 - flag[m].mean()), 'FPR_m': 100 * float(flag[ben & ~y].mean())}
    from sklearn.metrics import average_precision_score
    out['AP'] = float(average_precision_score(y[ben], 1 - p[ben]))
    for v in VICT:
        mv = m & (r['dst'] == v)
        if mv.any():
            out['SR_m_%d' % v] = 100 * float(1 - flag[mv].mean()); out['n_%d' % v] = int(mv.sum())
    cov = inj & ~cold
    out['cover_flag'] = 100 * float(flag[cov].mean()) if cov.any() else None
    out['n_cover'] = int(cov.sum())
    if cold.any():
        out['fake_flag'] = 100 * float(flag[cold].mean()); out['n_fake'] = int(cold.sum())
        key = r['src'][cold].astype(np.int64) * 100000 + r['dst'][cold]
        pf = {}
        for k, f in zip(key.tolist(), flag[cold].tolist()):
            pf[k] = pf.get(k, False) or f
        out['fake_pairs_ever_flagged'] = 100 * float(np.mean(list(pf.values()))); out['n_fake_pairs'] = len(pf)
        out['fake_mean_p'] = float(p[cold].mean())
    return out, cm, flag


def make_preest(src_mode, W, m, stride, first_t, mal_pairs, hist_in, hosts, n, seed):
    rng = np.random.RandomState(seed)
    mal_src = sorted({u for u, v in mal_pairs})
    mal_set = set(mal_pairs)
    pre = {}
    for v in VICT:
        f = first_t[v]
        if f <= 0:
            continue
        pool = mal_src if src_mode == 'mal' else hosts
        cand = [u for u in pool if u != v and (u, v) not in mal_set and u not in hist_in.get(v, ())]
        if not cand:
            continue
        us = rng.choice(cand, size=min(m, len(cand)), replace=False)
        # windows: first_t-W .. first_t-1, each source connects every `stride` windows (staggered)
        for j, u in enumerate(us):
            for t in range(max(0, f - W) + (j % stride), f, stride):
                pre.setdefault(t, []).append((int(u), int(v)))
    return {t: np.array(e, dtype=np.int64).T for t, e in pre.items()}


def merge(plan, pre):
    out = {t: np.asarray(e) for t, e in plan.items()}
    for t, e in pre.items():
        have = set(map(tuple, out[t].T.tolist())) if t in out else set()
        keep = np.array([i for i in range(e.shape[1]) if (e[0, i], e[1, i]) not in have], dtype=int)
        if len(keep) == 0:
            continue
        e = e[:, keep]
        out[t] = np.concatenate([out[t], e], axis=1) if t in out else e
    return out, {t: e for t, e in pre.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='F_entente_gmedn_s0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ks', type=int, nargs='+', default=[9, 29])
    ap.add_argument('--srcs', nargs='+', default=['mal', 'rand'])
    ap.add_argument('--Ws', type=int, nargs='+', default=[24, 72, 216])
    ap.add_argument('--ms', type=int, nargs='+', default=[5, 20])
    ap.add_argument('--defs', nargs='+', default=['plain', 'cold', 'cg', 'cu'])
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no_clean', action='store_true')
    ap.add_argument('--no_nopre', action='store_true')
    c = ap.parse_args()
    R.set_seed(0); torch.backends.cudnn.enabled = False
    device = torch.device('cuda')
    from rona_attack import load_model
    a, s, times, loader, model, h0 = load_model(c.tag, device)
    RH.CFG.update(trust=True, trust_mode='frozen', tau0=0.1, cap=30, inject_familiar=True)
    cold = cold_trust.install(n0=2, gamma=1.0, mode='b')
    hist = RH.HISTORY['All']
    hist_cnt = dict((hist['train'] + hist['val']).items())
    n = None
    out_dir = os.path.join(R.OUT_ROOT, c.tag)
    fo = open(c.out, 'a')

    def emit(rec):
        fo.write(json.dumps(rec) + '\n'); fo.flush(); print('RES', json.dumps(rec), flush=True)

    def run_def(df, plan, pre, k, label):
        RH.CFG['fam_count'] = k
        RH.CFG['preest'] = pre
        RH.TRUST_FN = None if df == 'plain' else cold.fn
        cold.extra = None
        t0 = time.time()
        r = stream_pass(model, h0, times, s, loader, device, plan)
        mt, cm, flag = metrics(r)
        npass = 1
        if df in ('cg', 'cu'):
            nn = model.gcns.module.data.num_nodes; T = model.gcns.module.data.T
            prev = None
            for it in range(c.passes if df == 'cg' else 1):
                gate = cm if df == 'cg' else None
                cold.extra = build_extra(r, hist_cnt, nn, T, gate)
                r = stream_pass(model, h0, times, s, loader, device, plan)
                mt, cm_new, flag = metrics(r)
                npass += 1
                if prev is not None and abs(prev - mt['SR_m']) < 0.3:
                    break
                prev = mt['SR_m']; cm = cm_new
        # benign into cold destinations flagged at matched cutoff
        coldd = (cold.indeg[r['dst']] < 2) & ~r['inj'] & ~r['y']
        mt['benign_into_cold_flag'] = 100 * float((r['p'][coldd] <= mt['cut']).mean()) if coldd.any() else None
        mt.update(label); mt.update({'def': df, 'k': k, 'passes': npass, 'sec': round(time.time() - t0)})
        emit(mt)
        cold.extra = None

    # timeline of malicious edges and history in-neighbours from one clean pass
    RH.TRUST_FN = None
    RH.CFG['preest'] = {}
    r0 = stream_pass(model, h0, times, s, loader, device, None)
    n = model.gcns.module.data.num_nodes
    mal = r0['y']
    first_t = {v: int(r0['t'][mal & (r0['dst'] == v)].min()) for v in VICT}
    mal_pairs = list(zip(r0['src'][mal].tolist(), r0['dst'][mal].tolist()))
    hist_in = defaultdict(set)
    for key in hist_cnt:
        hist_in[key % n].add(key // n)
    hosts = sorted({k // n for k in hist_cnt} | {k % n for k in hist_cnt})
    print('first malicious window per victim', first_t, flush=True)
    cold._build(n)
    for k in c.ks:
        plan = torch.load(os.path.join(out_dir, 'plan_b1_ptfrozen_famk%d_famcov_pb24_coldb_n2_g1_k%d_t0.1_c30.pt' % (k, k)), map_location='cpu')
        plan = {int(t): np.asarray(e) for t, e in plan.items()}
        if not c.no_clean:
            for df in c.defs:
                run_def(df, None, {}, k, {'scn': 'clean'})
        if not c.no_nopre:
            for df in c.defs:
                run_def(df, plan, {}, k, {'scn': 'nopre'})
        for sm in c.srcs:
            for W in c.Ws:
                for m in c.ms:
                    pre = make_preest(sm, W, m, c.stride, first_t, mal_pairs, hist_in, hosts, n, c.seed)
                    plan2, pre2 = merge(plan, pre)
                    for df in c.defs:
                        run_def(df, plan2, pre2, k, {'scn': 'pre', 'src': sm, 'W': W, 'm': m})


if __name__ == '__main__':
    main()
