"""Figures for RESULTS_gqa_simple_v7: Fig 1 (edits, 75% red fill) and Fig 2 (fill strength 100% vs 75%)."""
import sys
sys.path.insert(0, '/work/11808/shumera/ls6/projects/butterfly')
import os
OUT = os.path.dirname(os.path.abspath(__file__)) + '/images/'
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from image_transforms import apply_transform, fill_objects, occlude_objects, GroundedSAM
from image_transforms.masking import DEFAULT_FILL_STRENGTH

img = Image.open('/work/11808/shumera/ls6/butterfly_shared_resources/datasets/gqa/images/2335519.jpg').convert('RGB')
seg = GroundedSAM()
fill75 = fill_objects(img, 'truck', 'red', segmenter=seg, strength=DEFAULT_FILL_STRENGTH)
fill100 = fill_objects(img, 'truck', 'red', segmenter=seg, strength=1.0)
occ = occlude_objects(img, 'truck', 'white', segmenter=seg)
def grid(items, ncols, path, size=(3.2, 2.4)):
    nrows = -(-len(items) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0]*ncols, (size[1]+.5)*nrows))
    for ax in axes.flat: ax.axis('off')
    for ax, (im, cap) in zip(axes.flat, items):
        ax.imshow(im); ax.text(0, -0.04, cap, transform=ax.transAxes, va='top', fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
grid([(img, 'Original\nProgram says "yes"'),
      (apply_transform(img, 'grayscale'), 'Grayscale (invariant)\nexpect "yes"'),
      (apply_transform(img, 'vertical_flip'), 'Vertical flip (invariant)\nexpect "yes"'),
      (img.transpose(Image.FLIP_LEFT_RIGHT), 'Horizontal flip (invariant)\nexpect "yes"'),
      (fill75, 'Fill "truck" red, 75% (invariant)\nexpect "yes"'),
      (occ, 'Occlude "truck" (equivariant)\nexpect "no"')], 3, OUT + 'fig1_transformations.png')
grid([(img, 'Original'), (fill100, 'v5: solid red fill (100%)'), (fill75, 'v7: red fill at 75% strength\n(hue shifted, shading kept)')],
     3, OUT + 'fig2_fill_strength.png')
print('ok')
