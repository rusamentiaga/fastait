#%% Setup
"""Explore the R_002 evaluation in Jupyter or the VS Code Interactive Window."""
from pathlib import Path

from IPython import get_ipython

ipython = get_ipython()
if ipython is not None:
    ipython.run_line_magic('matplotlib', 'widget')

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

from fastait import plot
from fastait.data import extract_cooling
from fastait.eval import evaluate
from fastait.metrics import EvaluationContext
from fastait.pct import pct
from fastait.ppt import ppt
from fastait.statistics import skewness

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Use the script location in Python and the repository directory in interactive cells.
project_dir = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
data_dir = project_dir / 'data'


#%% Load and prepare R_002
sequence_path = data_dir / 'data' / 'R_002.mat'
mask_path = data_dir / 'labels' / 'automated_mask' / 'R_002.png'

# Crop both inputs to the same ROI as in the simple demo.
rows, cols = slice(28, -38), slice(72, -63)
thermal = loadmat(sequence_path, variable_names=['imageArray'])['imageArray']
frames = np.ascontiguousarray(thermal[rows, cols, :].transpose(2, 0, 1), dtype=np.float32)
with Image.open(mask_path) as image:
    grayscale_mask = np.array(image.convert('L'))[rows, cols]

images = torch.from_numpy(frames).to(device)
mask = torch.from_numpy(grayscale_mask != 0).to(device)
cooling = extract_cooling(images)


#%% Identify and display defects
eval_context = EvaluationContext(cooling, mask=mask)
plot.show_defects(grayscale_mask, eval_context.defects)


#%% Evaluate skewness
# Reuse the context to avoid detecting defects again.
skewness_output = skewness(cooling)
skewness_results, _ = evaluate(skewness_output, eval_context=eval_context)


#%% Evaluate PPT
ppt_output = ppt(cooling)
ppt_results, _ = evaluate(ppt_output, eval_context=eval_context)


#%% Evaluate PCT
pct_output = pct(cooling, n_components=4)
pct_results, _ = evaluate(pct_output, eval_context=eval_context)


#%% Inspect the regions used by the metrics
# Show the cached signal and noise regions alongside the inner Sobel boundaries.
plot.show_metric_regions(grayscale_mask, eval_context)


#%% Collect the evaluation results
evaluation_results = {
    'Skewness': skewness_results,
    'PPT': ppt_results,
    'PCT': pct_results,
}

#%% Print the best results for defect 1
print(f'Device: {device}')
for method, results in evaluation_results.items():
    for metric, result in results[1].items():
        if metric == 'bbox':
            continue
        print(
            f'{method}, defect 1, {metric}: best value {result["best_value"]:.4g}, '
            f'output index {result["best_index"]} (zero-based)'
        )