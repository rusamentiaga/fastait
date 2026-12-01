#%% Setup
"""Run three thermographic methods and evaluate their outputs on the R_002 sample."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

from fastait.data import extract_cooling

from fastait.eval import evaluate
from fastait.pct import pct
from fastait.ppt import ppt
from fastait.statistics import skewness

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
project_dir = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
data_dir = project_dir / 'data'


#%% Load and prepare R_002
sequence_path = data_dir / 'data' / 'R_002.mat'
mask_path = data_dir / 'labels' / 'automated_mask' / 'R_002.png'

# Crop both inputs to the manually defined ROI.
rows, cols = slice(28, -38), slice(72, -63)
thermal = loadmat(sequence_path, variable_names=['imageArray'])['imageArray']
frames = np.ascontiguousarray(thermal[rows, cols, :].transpose(2, 0, 1), dtype=np.float32)
with Image.open(mask_path) as image:
    defect_pixels = np.asarray(image.convert('L'))[rows, cols] != 0

images = torch.from_numpy(frames).to(device)
mask = torch.from_numpy(defect_pixels).to(device)
cooling = extract_cooling(images)


#%% Evaluate skewness
skewness_results, eval_context = evaluate(skewness(cooling), mask=mask)


#%% Evaluate PPT
# Reuse the first context to avoid detecting defects and computing their regions again.
ppt_results, _ = evaluate(ppt(cooling), eval_context=eval_context)


#%% Evaluate PCT
pct_results, _ = evaluate(pct(cooling, n_components=4), eval_context=eval_context)


#%% Collect the evaluation results
evaluation_results = {
    'Skewness': skewness_results,
    'PPT': ppt_results,
    'PCT': pct_results,
}


#%% Save the evaluation as JSON
def to_json_value(value):
    """Convert nested evaluation results to standard JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return to_json_value(value.tolist())
    if isinstance(value, np.generic):
        return to_json_value(value.item())
    if isinstance(value, dict):
        return {str(key): to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


json_path = project_dir / 'results' / 'demo_eval_results.json'
json_path.parent.mkdir(parents=True, exist_ok=True)
json_path.write_text(
    json.dumps(to_json_value(evaluation_results), indent=2, allow_nan=False) + '\n',
    encoding='utf-8',
)
print(f'Evaluation results saved to: {json_path}')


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
