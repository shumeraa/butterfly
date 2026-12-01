"""All numbers for RESULTS_gqa_simple_v7.md (v7 and v5, same definitions as hybrid_analysis.py). Prints JSON-ish text."""
import json, random, re, statistics as st
from collections import Counter
R = '/work/11808/shumera/ls6/butterfly_shared_resources/datasets/viz_program_eval_600/'

def load(v):
    ds = {}; cm = {}
    for l in open(R + v + '/dataset.jsonl'):
        r = json.loads(l); ds[r['questionId']] = r
    for l in open(R + v + '/metamorphic_eval/comparison.jsonl'):
        r = json.loads(l); cm[r['questionId']] = r
    Q = []
    for q, r in ds.items():
        n = len(r['real_correct']); c = cm[q]
        meta = c.get('metamorphic_scores') or [0.0]*n
        outs = [o if e is None and o is not None else f'__err{i}' for i, (o, e) in enumerate(zip(r['real_outputs'], r['real_errors']))]
        cnt = Counter(outs)
        Q.append(dict(q=q, question=r['question'], answer=str(r['answer']), rc=[float(x) for x in r['real_correct']],
                      vu=list(r['unit_test_scores']), meta=list(meta), has=c['has_tests'], nmeta=c.get('n_tests', 0),
                      vote=[cnt[o] for o in outs], tr=c.get('transformations') or [], err=[e is not None for e in r['real_errors']]))
    return Q

def pick(scores, rc, *tb):
    idx = list(range(len(rc)))
    for key in (scores,) + tb:
        top = max(key[i] for i in idx); idx = [i for i in idx if key[i] == top]
    return sum(rc[i] for i in idx)/len(idx)
def z(x):
    m, s = st.mean(x), st.pstdev(x); return [(v-m)/s if s > 0 else 0.0 for v in x]
SEL = {
 'random': lambda d: sum(d['rc'])/len(d['rc']),
 'majority vote': lambda d: pick(d['vote'], d['rc']),
 'ViUniT': lambda d: pick(d['vu'], d['rc']),
 'metamorphic': lambda d: pick(d['meta'], d['rc']),
 'oracle': lambda d: max(d['rc']),
 'ViUniT>meta': lambda d: pick(d['vu'], d['rc'], d['meta']),
 'meta>ViUniT': lambda d: pick(d['meta'], d['rc'], d['vu']),
 'pooled': lambda d: pick([(5*a+d['nmeta']*b)/(5+d['nmeta']) for a, b in zip(d['vu'], d['meta'])], d['rc']),
}
def boot(diffs, n=5000, seed=0):
    rng = random.Random(seed); b = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return st.mean(diffs), b[int(.025*n)], b[int(.975*n)-1]
def fmt(t): return f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
def auc(Q, key):
    num = den = 0
    for d in Q:
        s = d[key]
        for i, ci in enumerate(d['rc']):
            for j, cj in enumerate(d['rc']):
                if ci == 1 and cj == 0: den += 1; num += 1 if s[i] > s[j] else .5 if s[i] == s[j] else 0
    return num/den

def report(v):
    Q = load(v); M = [d for d in Q if 0 < sum(d['rc']) < len(d['rc'])]
    V = {k: [f(d) for d in Q] for k, f in SEL.items()}
    print(f'\n######## {v}: n={len(Q)} mixed={len(M)} allwrong={sum(sum(d["rc"])==0 for d in Q)} allright={sum(sum(d["rc"])==len(d["rc"]) for d in Q)}')
    for name, S in (('all', Q), ('mixed', M)):
        print(f'-- Table1 {name}')
        for k in ('random', 'majority vote', 'ViUniT', 'metamorphic', 'oracle', 'ViUniT>meta', 'meta>ViUniT', 'pooled'):
            print(f'  {k:14s} {st.mean(SEL[k](d) for d in S):.3f}')
        for a, b in (('metamorphic', 'random'), ('metamorphic', 'ViUniT'), ('majority vote', 'ViUniT'), ('ViUniT>meta', 'ViUniT'), ('meta>ViUniT', 'ViUniT'), ('pooled', 'ViUniT')):
            print(f'  {a} - {b}: {fmt(boot([SEL[a](d)-SEL[b](d) for d in S]))}')
    print('-- program-level (all programs)')
    flat = [(m, c) for d in Q for m, c in zip(d['meta'], d['rc'])]
    p1 = [c for m, c in flat if m == 1.0]; p0 = [c for m, c in flat if m < .5]; pm = [c for m, c in flat if .5 <= m < 1]
    print(f'  meta=1: n={len(p1)} correct={st.mean(p1):.3f}; .5<=m<1: n={len(pm)} {st.mean(pm):.3f}; <.5: n={len(p0)} {st.mean(p0):.3f}')
    print(f'  within-q AUC vu={auc(Q,"vu"):.3f} meta={auc(Q,"meta"):.3f} vote={auc(Q,"vote"):.3f}')
    tied = [d for d in Q if len(set(d['vu'])) == 1]; tm = [d for d in tied if d in M]
    print(f'  viunit all tied: {len(tied)}, mixed among them {len(tm)}: viunit {st.mean(SEL["ViUniT"](d) for d in tm):.3f} meta {st.mean(SEL["metamorphic"](d) for d in tm):.3f}')
    print('-- slices (mixed)')
    def sl(name, S):
        print(f'  {name:34s} n={len(S):3d} rand={st.mean(SEL["random"](d) for d in S):.2f} vu={st.mean(SEL["ViUniT"](d) for d in S):.2f} meta={st.mean(SEL["metamorphic"](d) for d in S):.2f}')
    sl('yes', [d for d in M if d['answer'] == 'yes']); sl('no', [d for d in M if d['answer'] == 'no'])
    sl('open', [d for d in M if d['answer'] not in ('yes', 'no')])
    lr = lambda d: re.search(r'\b(left|right)\b', d['question'], re.I) is not None
    sl('lr', [d for d in M if lr(d)]); sl('not lr', [d for d in M if not lr(d)])
    f = lambda d: 'hflip' in d['tr']
    print(f'  hflip kept: lr {st.mean(f(d) for d in M if lr(d)):.2f}  non-lr {st.mean(f(d) for d in M if not lr(d)):.2f}  (all q: lr {st.mean(f(d) for d in Q if lr(d)):.2f} non {st.mean(f(d) for d in Q if not lr(d)):.2f})')
    nw = sum(e for d in M for c, e in zip(d['rc'], d['err']) if c == 0); tw = sum(1 for d in M for c in d['rc'] if c == 0)
    print(f'  crashed wrong programs on mixed: {nw}/{tw}')
    nc = [d for d in M if not any(d['err'])]
    print(f'  mixed no-crash n={len(nc)} random={st.mean(SEL["random"](d) for d in nc):.2f} vu={st.mean(SEL["ViUniT"](d) for d in nc):.2f} meta={st.mean(SEL["metamorphic"](d) for d in nc):.2f}')
    print('-- by transform (mixed)')
    for t in ('occlude_bbox', 'fill_color', 'hflip', 'vflip', 'grayscale'):
        S = [d for d in M if t in d['tr']]
        if S: print(f'  {t:13s} n={len(S):3d} rand={st.mean(SEL["random"](d) for d in S):.2f} vu={st.mean(SEL["ViUniT"](d) for d in S):.2f} meta={st.mean(SEL["metamorphic"](d) for d in S):.2f}')
    for t in ('occlude_bbox', 'fill_color'):
        S = [d for d in Q if t in d['tr']]
        print(f'  ALL q with {t}: n={len(S)}  meta {st.mean(SEL["metamorphic"](d) for d in S):.3f} vu {st.mean(SEL["ViUniT"](d) for d in S):.3f}')
    print('  tests/question:', sorted(Counter(d['nmeta'] for d in Q).items()), 'no-test:', sum(not d['has'] for d in Q))
    print('  transform counts:', Counter(t for d in Q for t in d['tr']))
    return Q, M

import sys
VA, VB = (sys.argv[1:3] if len(sys.argv) > 2 else ('gqa-simple-v5', 'gqa-simple-v7'))
Q5, M5 = report(VA); Q7, M7 = report(VB)
print('\n######## v7 vs v5 paired (same questions)')
d5 = {d['q']: d for d in Q5}; d7 = {d['q']: d for d in Q7}
for name, ids in (('all', list(d5)), ('mixed', [d['q'] for d in M5])):
    for k in ('metamorphic', 'meta>ViUniT', 'ViUniT>meta', 'pooled'):
        print(f'  {name} {k}: v7-v5 {fmt(boot([SEL[k](d7[q])-SEL[k](d5[q]) for q in ids]))}')
print('  same mixed set:', {d['q'] for d in M5} == {d['q'] for d in M7})
# same-transform-set subsets: questions whose transform set did not change
same = [q for q in d5 if sorted(d5[q]['tr']) == sorted(d7[q]['tr'])]
print('  questions with identical transform set:', len(same))
Ms = [q for q in same if q in {d['q'] for d in M5}]
print(f'   mixed identical: n={len(Ms)} meta v5 {st.mean(SEL["metamorphic"](d5[q]) for q in Ms):.3f} v7 {st.mean(SEL["metamorphic"](d7[q]) for q in Ms):.3f}')
diff = [q for q in d5 if sorted(d5[q]['tr']) != sorted(d7[q]['tr']) and q in {d['q'] for d in M5}]
print(f'   mixed changed: n={len(diff)} meta v5 {st.mean(SEL["metamorphic"](d5[q]) for q in diff):.3f} v7 {st.mean(SEL["metamorphic"](d7[q]) for q in diff):.3f}')
# fill: questions that had fill in v5, v7 both/lost
for t in ('fill_color', 'occlude_bbox'):
    a = {q for q in d5 if t in d5[q]['tr']}; b = {q for q in d7 if t in d7[q]['tr']}
    print(f'  {t}: v5 {len(a)} v7 {len(b)} both {len(a&b)} only5 {len(a-b)} only7 {len(b-a)}')
    both = [q for q in a & b if q in {d['q'] for d in M5}]
    if both: print(f'    both & mixed n={len(both)} meta v5 {st.mean(SEL["metamorphic"](d5[q]) for q in both):.3f} v7 {st.mean(SEL["metamorphic"](d7[q]) for q in both):.3f}')
    for nm, S in (('only5', a-b), ('only7', b-a)):
        S = [q for q in S if q in {d['q'] for d in M5}]
        if S: print(f'    {nm} mixed n={len(S)} meta v5 {st.mean(SEL["metamorphic"](d5[q]) for q in S):.3f} v7 {st.mean(SEL["metamorphic"](d7[q]) for q in S):.3f} vu {st.mean(SEL["ViUniT"](d5[q]) for q in S):.3f}')
print('\n######## extra paired CIs (v7-v5 metamorphic)')
mset = {d['q'] for d in M5}
def ci(name, ids): print(f'  {name}: n={len(ids)} {fmt(boot([SEL["metamorphic"](d7[q])-SEL["metamorphic"](d5[q]) for q in ids]))}')
ci('mixed, identical transform set', [q for q in same if q in mset])
ci('mixed, transform set changed', diff)
ci('mixed, fill in both', [q for q in {q for q in d5 if 'fill_color' in d5[q]['tr']} & {q for q in d7 if 'fill_color' in d7[q]['tr']} if q in mset])
ci('mixed, fill dropped in v7', [q for q in d5 if 'fill_color' in d5[q]['tr'] and 'fill_color' not in d7[q]['tr'] and q in mset])
ci('mixed, left/right q', [d['q'] for d in M5 if re.search(r'\b(left|right)\b', d['question'], re.I)])
ci('mixed, open-ended', [d['q'] for d in M5 if d['answer'] not in ('yes','no')])
