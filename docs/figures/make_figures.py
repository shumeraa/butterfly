"""Draw the README figures from the saved v5 run (reads Lonestar6 paths, CPU only).

    python docs/figures/make_figures.py

Captions, outputs and scores are read from the run, not typed in. The truck figure shows the
expected answers for a question whose rules are given in butterfly/llm_judge/versions/gqa-simple-v5.
"""
import glob
import json
import pickle
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path('/work/11808/shumera/ls6/butterfly_shared_resources/datasets')
RUN = DATA / 'viz_program_eval_600/gqa-simple-v5'
QID, A, B = '01938746', 1, 4      # the two programs ViUniT ties: indices into the five candidates
INK, MUTED, LINE = '#1f1f1e', '#5f5e5a', '#d9d8d3'
GOOD, BAD, ACCENT, WARN = '#0b7a0b', '#c62f2f', '#2a78d6', '#8a5200'

plt.rcParams['text.color'] = INK


def canvas(w, h):
    """Figure whose data units are inches, with y pointing down."""
    fig = plt.figure(figsize=(w, h), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis('off')
    return fig, ax


def picture(ax, img, x, y, w, h, edge=LINE, lw=1):
    ax.imshow(img, extent=(x, x + w, y + h, y), aspect='auto', interpolation='lanczos', zorder=2)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=edge, lw=lw, zorder=3))


def verdict(ax, x, y, answer, ok, size=12):
    """'yes' followed by a tick or a cross."""
    ax.text(x - .06, y, f'“{answer}”', ha='right', va='center', size=size)
    ax.text(x + .04, y, '✓' if ok else '✗', ha='left', va='center', size=size + 2, weight='bold',
            color=GOOD if ok else BAD)


def save(fig, ax, name):
    w, h = fig.get_size_inches()
    ax.set(xlim=(0, w), ylim=(h, 0))
    fig.savefig(HERE / name, dpi=200, pil_kwargs={'quality': 90})
    plt.close(fig)


def edits():
    sheet = Image.open(HERE.parent / 'writeup/fig1_transformations.png').convert('RGB')
    panel = lambda c, r: sheet.crop(([0, 419, 838][c], [0, 319][r], [410, 829, 1247][c], [306, 625][r]))
    cells = [('Original', panel(0, 0), None), ('Horizontal flip', panel(0, 1), 'yes'), ('Vertical flip', panel(2, 0), 'yes'),
             ('Grayscale', panel(1, 0), 'yes'), ('Fill truck with red', panel(1, 1), 'yes'), ('Occlude truck', panel(2, 1), 'no')]
    fig, ax = canvas(10, 7.05)
    ax.text(.2, .32, '“Is there a truck in the photograph?”', size=17, weight='bold', va='center')
    w, h = 3.1, 2.31
    for i, (name, img, want) in enumerate(cells):
        x, y = .2 + (i % 3) * 3.25, .68 + (i // 3) * 3.2
        picture(ax, img, x, y, w, h, edge=ACCENT if want == 'no' else LINE, lw=3 if want == 'no' else 1)
        ax.text(x, y + h + .19, name, size=13, weight='bold', va='center')
        if want is None:
            ax.text(x, y + h + .43, 'The program says “yes”', size=12, va='center')
        else:
            note = 'Truck still there: should stay “yes”' if want == 'yes' else 'Truck gone: should become “no”'
            ax.text(x, y + h + .43, note, size=12, va='center')
    save(fig, ax, 'edits.jpg')


def load():
    row = next(r for r in map(json.loads, open(RUN / 'dataset.jsonl')) if r['questionId'] == QID)
    def find(files):
        for f in files:
            for r in pickle.load(open(f, 'rb')):
                if r.get('question', r.get('query')) == row['question'] and str(r['imageId']) == str(row['imageId']):
                    return r
        raise LookupError(QID)
    has = lambda f: QID in Path(f).read_text()
    viunit = find([f.replace('dataset.jsonl', 'data.p') for f in glob.glob(f'{DATA}/viz_program_eval*/full/chunk_*/dataset.jsonl') if has(f)])
    meta = find([f.replace('ids.txt', 'run/data.p') for f in glob.glob(f'{RUN}/metamorphic_eval/chunk_*/ids.txt') if has(f)])
    return row, viunit, meta


def outcomes(record, program):
    tests = record['unit_test_results'][0][program]['results']
    return [(t['results'][0]['output'], t['results'][0]['acc'] == 1) for t in tests]


def score(ax, x, y, res, picked=None):
    ax.text(x, y, f'{sum(ok for _, ok in res)}/{len(res)}', ha='center', va='center', size=17, weight='bold')
    if picked:
        ax.text(x, y + .25, picked, ha='center', va='center', size=11, color=GOOD, weight='bold')


def heading(ax, title, row):
    ax.text(.2, .3, title, size=17, weight='bold', va='center')
    ax.text(.2, .64, f'“{row["question"]}” The correct answer is “{row["answer"]}”.', size=13, va='center')


def rows(ax, ys, truth):
    for y, name, t in zip(ys, ('Program 2', 'Program 5'), truth):
        ax.plot([.2, 9.8], [y - .34] * 2, color=LINE, lw=1)
        ax.text(.2, y - .1, name, size=13, weight='bold', va='center')
        ax.text(.2, y + .13, t, size=11, color=MUTED, va='center')


def viunit_figure(row, rec):
    # What is wrong with each bad test (checked by eye).
    faults = {1: ('Image is wrong:', 'camera is missing'), 2: ('Answer is wrong:', 'should be “no”')}
    fig, ax = canvas(10, 6.15)
    heading(ax, 'ViUniT: test on generated images', row)
    w, x0, step = 1.42, 1.5, 1.5
    for i, ((caption, want), img) in enumerate(zip(rec['selected_unit_tests'], rec['unit_test_images'])):
        x, bad = x0 + i * step, i in faults
        text = caption.strip('" ')
        ax.text(x, 2.02, '\n'.join(textwrap.wrap(text, 19)), size=9, va='bottom', color=MUTED, linespacing=1.15)
        picture(ax, Image.open(img[0]).convert('RGB').crop((0, 0, 358, 322)), x, 2.1, w, w * 322 / 358, edge=BAD if bad else LINE, lw=3 if bad else 1)
        ax.text(x + w / 2, 3.58, f'Expects “{want}”', size=12, weight='bold', ha='center', va='center', color=BAD if bad else INK)
        if bad:
            for yy, line in zip((3.8, 3.98), faults[i]):
                ax.text(x + w / 2, yy, line, size=10.5, ha='center', va='center', color=BAD)
        for y, p in ((4.48, A), (5.20, B)):
            verdict(ax, x + w / 2 + .12, y, *outcomes(rec, p)[i])
    ax.text(.2, 2.02, 'Caption', size=11, va='bottom', color=MUTED)
    ax.text(.2, 2.73, 'Generated\nimage', size=11, va='center', color=MUTED)
    ax.text(9.4, 3.96, 'Score', size=11, color=MUTED, ha='center', va='center')
    rows(ax, (4.48, 5.20), ('wrong', 'correct'))
    for y, p in ((4.48, A), (5.20, B)):
        score(ax, 9.4, y, outcomes(rec, p))
    ax.plot([.2, 9.8], [5.58] * 2, color=LINE, lw=1)
    ax.text(.2, 5.86, 'A tie. ViUniT can’t tell the wrong program from the correct one.', size=13, weight='bold', va='center')
    save(fig, ax, 'viunit_failure.jpg')


def butterfly_figure(row, rec):
    names = {'occlude_bbox': 'Occlude camera', 'hflip': 'Horizontal flip', 'vflip': 'Vertical flip'}
    rules = {'occlude_bbox': 'Should be “no”', 'hflip': 'Should stay the same', 'vflip': 'Should stay the same'}
    kinds = [m['transformation'] for m in rec['unit_test_metadata']]
    original = Image.open(DATA / 'gqa/images' / row['image_path']).convert('RGB')
    imgs = [original] + [Image.open(i[0]).convert('RGB') for i in rec['unit_test_images']]
    fig, ax = canvas(10, 5.0)
    heading(ax, 'Butterfly: test on edits of the original image', row)
    w, x0, step = 1.8, 1.5, 1.88
    for i, img in enumerate(imgs):
        x, k = x0 + i * step, kinds[i - 1] if i else None
        picture(ax, img, x, 1.37, w, w * 333 / 500)
        ax.text(x, 1.22, names[k] if k else 'Original', size=12.5, weight='bold', va='center')
        ax.text(x + w / 2, 2.77, rules[k] if k else 'First answer', size=11.5, ha='center', va='center')
        if k == 'occlude_bbox':     # checked by eye
            ax.text(x + w / 2, 2.97, 'Right rule, boxes too big', size=10.5, ha='center', va='center', color=WARN)
        for y, p in ((3.43, A), (4.15, B)):
            if k:
                verdict(ax, x + w / 2 + .12, y, *outcomes(rec, p)[i - 1])
            else:
                ax.text(x + w / 2, y, f'“{row["real_outputs"][p]}”', size=12, ha='center', va='center')
    ax.text(9.4, 2.77, 'Score', size=11, color=MUTED, ha='center', va='center')
    rows(ax, (3.43, 4.15), ('wrong', 'correct'))
    score(ax, 9.4, 3.43, outcomes(rec, A))
    score(ax, 9.4, 4.15, outcomes(rec, B))
    ax.plot([.2, 9.8], [4.51] * 2, color=LINE, lw=1)
    ax.text(.2, 4.76, 'Tie broken. Program 2 still says “yes” with the camera covered, so we pick Program 5.', size=13, weight='bold', va='center')
    save(fig, ax, 'butterfly_fix.jpg')


if __name__ == '__main__':
    edits()
    row, viunit, meta = load()
    assert row['answer'] == 'no' and row['real_outputs'][A] == 'yes' and row['real_outputs'][B] == 'no'
    viunit_figure(row, viunit)
    butterfly_figure(row, meta)
