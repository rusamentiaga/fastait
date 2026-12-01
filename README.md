# **FastAIT**

**FastAIT** is an open-source project for **accelerated post-processing in active infrared thermography (AIT)** using modern **GPU computing**.

- Optimized implementations of widely used thermographic analysis post-processing methods for nondestructive testing (NDT).
- An evaluation framework for quantifying defect visibility in post-processed thermographic images.
- A benchmark for measuring the runtime of thermographic post-processing techniques.

## Overview

The project includes functionalities for:
- Loading and managing thermographic image sequences  
- Normalizing and preprocessing thermal data  
- Extracting heating and cooling
- Applying post-processing techniques:
  - **Skewness**
  - **Kurtosis**
  - **Pulse Phase Thermography (PPT)**
  - **Principal Component Thermography (PCT)**
  - **Thermographic Signal Reconstruction (TSR)**
  - **Autoencoders:**
    - **Multilayer Perceptron Autoencoder (MLP AE)** follows the method described by Liu et al. (2023) and was implemented using code provided by Salah et al. (2026). [Liu et al., *Deep Autoencoder Thermography for Defect Detection of Carbon Fiber Composites*](https://doi.org/10.1109/TII.2022.3172902) · [Salah et al., *Principal component analysis guided autoencoding for structured dimensionality reduction in active infrared thermography*](https://doi.org/10.1038/s41598-026-72242-2)
    - **Convolutional Autoencoder (Conv AE)** was implemented following the one-dimensional convolutional autoencoder described by Zhang et al. (2024). [*One-dimensional deep convolutional autoencoder active infrared thermography: Enhanced visualization of internal defects in FRP composites*](https://doi.org/10.1016/j.compositesb.2024.111216)
- Evaluating thermographic results per defect in each post-processing output image/frame with the corresponding metrics:
  - **Signal and noise metrics** compare the defect (signal) with the surrounding background (noise) from which it must be distinguished for detection. There is no standardized procedure for defining these regions, so FastAIT follows the procedure in the section “Prior Knowledge Available About the Inspected Specimen and the Positions of the Defects” of the referenced study. [Usamentiaga, Ibarra-Castanedo, and Maldague (2018), *More than Fifty Shades of Grey*](https://doi.org/10.1007/s10921-018-0479-z)

    The defect mask defines the signal region. A first morphological dilation creates a transition band around the defect. A second dilation creates an outer band beyond the transition band. The outer band defines the noise region after excluding all labeled defects. Each dilation radius is based on the area of the mask being dilated.

    For each defect and output image, FastAIT computes the mean intensities ($\mu_s$, $\mu_n$) and population standard deviations ($\sigma_s$, $\sigma_n$) of the signal and noise regions. The metrics use these statistics to quantify how strongly the defect stands out from its background.

    **Signal-to-noise ratio (SNR)** has several formulations in the literature. A commonly used formulation, also known as the **contrast-to-noise ratio (CNR)** and denoted here by $\mathrm{SNR}_A$, uses the noise standard deviation. FastAIT also implements $\mathrm{SNR}_B$, which uses the square root of the average of the signal and noise variances. Both are reported on a linear scale and use $\varepsilon = 10^{-8}$ in the denominator. **Weber contrast** ($C_{\mathrm{Weber}}$) expresses the absolute difference in mean intensity relative to the background mean.

    ```math
    \begin{aligned}
    \mathrm{SNR}_A &= \frac{\lvert \mu_s - \mu_n \rvert}{\sigma_n + \varepsilon} \\
    \mathrm{SNR}_B &= \frac{\lvert \mu_s - \mu_n \rvert}{\sqrt{(\sigma_s^2 + \sigma_n^2)/2} + \varepsilon} \\
    C_{\mathrm{Weber}} &= \left\lvert \frac{\mu_s - \mu_n}{\mu_n} \right\rvert \qquad (\mu_n \ne 0)
    \end{aligned}
    ```

    Weber contrast is undefined when the mean background intensity is zero.

  - **Boundary gradient energy** uses the defect's inner contour. FastAIT extracts the contour by subtracting the eroded defect mask from the original mask, normalizes the output image to $[0,1]$, and computes horizontal and vertical gradients ($G_x$, $G_y$) with $3 \times 3$ Sobel kernels. The metric averages $G_x^2 + G_y^2$ over the contour pixels.
- Visualizing detected defects in the provided mask and the regions used by the evaluation metrics

## Installation

FastAIT requires **Python 3.11 or later**.

### Local installation (development mode)

```bash
git clone https://github.com/rusamentiaga/fastait.git
cd fastait
pip install -r requirements.txt
```

### Install directly from GitHub (recommended)

```bash
pip install git+https://github.com/rusamentiaga/fastait.git
```

## Usage

### Evaluation demo

From the repository root, download the example dataset and run the evaluation on the `R_002` sequence. Skip the download if the dataset is already available.

```bash
bash download_test_data.sh
python demo_evaluation_simple.py
```

The demo evaluates Skewness, PPT, and PCT on CUDA when available, or on CPU. It creates the repository's `results/` directory if needed and writes `results/demo_eval_results.json`. For each method and defect, the JSON includes the defect's bounding box and each metric's scores across the output images, best score, and zero-based index of the best output image. The terminal prints the saved path and the best score and index for each method and metric for defect 1.

### Visualization demos

Run the visualization demos by cell in Jupyter or the VS Code Interactive Window from the repository root. Both demos activate Matplotlib's interactive widget backend (`ipympl`) with `%matplotlib widget`.

- [`demo_methods_visualization.py`](demo_methods_visualization.py) lets you explore all seven methods.
- [`demo_evaluation_visualized.py`](demo_evaluation_visualized.py) lets you inspect detected defects and the regions used by the metrics.

### Post-processing methods

```python
from fastait.statistics import skewness, kurtosis
from fastait.ppt import ppt
from fastait.pct import pct
from fastait.tsr import tsr
from fastait.ae import mlp_ae, conv_ae

# data (torch.Tensor): Tensor of shape (N, H, W)
data_skewness = skewness(data)
data_kurtosis = kurtosis(data)
data_phase = ppt(data)
data_pct = pct(data, n_components=50)
tsr_res = tsr(data, degree=5)
data_tsr = tsr_res.reconstruction()
data_der1 = tsr_res.first_derivative()
data_der2 = tsr_res.second_derivative()
data_mlp = mlp_ae(data)
# The convolutional autoencoder requires a frame count divisible by 8.
data_conv = conv_ae(data[: (data.shape[0] // 8) * 8])
```

Both autoencoders train on the input sequence and return spatial maps of the learned features. The convolutional example assumes at least eight input frames.

### Evaluate defects

```python
from fastait.eval import evaluate

# mask is a boolean tensor of shape (H, W) on the same device as the outputs.
skew_scores, context = evaluate(data_skewness, mask=mask)
ppt_scores, _ = evaluate(data_phase, eval_context=context)

best = ppt_scores[1]["SNR_A"]  # Assumes at least one defect is detected.
print(best["best_value"], best["best_index"])
```

The evaluation context lets you reuse defect geometry across methods. Each metric returns one score per output image and identifies the best-scoring output for each defect.

### View the sequences

To interactively browse through a thermographic image sequence, the `show` function can be used.

```python
%matplotlib widget

from fastait.plot import show

show(images)
```

Notes:

* `images` should be a 2D or 3D torch.Tensor of shape (H, W) for a single image or (N, H, W) for a sequence.

* A slider will appear below the image if multiple frames are provided.

* The plotting functions in `fastait.plot` are designed to work with Matplotlib's interactive widget backend (`ipympl`). In Jupyter or the VS Code Interactive Window, enable it with `%matplotlib widget` before creating a plot to use interactive controls such as the frame slider.

### Benchmarking

Run the synthetic benchmark from the repository root.

```bash
python benchmark.py
```

The script generates synthetic inputs and runs on CPU and also on GPU if CUDA is available. The five classical methods (Skewness, Kurtosis, PCT, TSR, and PPT) cover all 18 combinations per device: image sizes of 128 × 128, 256 × 256, and 512 × 512 pixels, frame counts of 500, 1,000, and 2,000, and the `float32` and `float64` dtypes.

To keep runtimes down, each autoencoder is benchmarked on just one configuration per device. Both use 128 × 128 images in `float32`. MLP AE uses 500 frames, and Conv AE uses the first 496 because its input length must be a multiple of eight.

After the run finishes, the script creates the repository's `results/` directory if needed, writes `results/benchmark_results.csv` alongside the evaluation JSON, and prints the saved path. Each row identifies the method, input size, and dtype. The CSV records mean times and 95% confidence intervals in milliseconds in separate columns for each device. The autoencoder configurations skipped during the run have empty timing and confidence interval cells.

The benchmark uses PyTorch's adaptive timing. Each timed autoencoder call includes training from scratch and feature extraction, with the default 100 epochs for MLP AE and 50 for Conv AE.

## Benchmark results

The table shows mean GPU times for the smallest synthetic configuration, measured on an **NVIDIA GeForce RTX 5090** with PyTorch 2.8.0 and CUDA 12.8. The input consists of 128 × 128 images in `float32`. Conv AE uses the first 496 of the 500 synthetic frames.

| Method   | Frames | Mean time (ms) |
|----------|-------:|---------------:|
| Skewness |    500 |          0.084 |
| Kurtosis |    500 |          0.095 |
| PPT      |    500 |          0.181 |
| TSR      |    500 |          0.423 |
| PCT      |    500 |          4.541 |
| MLP AE   |    500 |        680.274 |
| Conv AE  |    496 |     19,797.447 |

## License

This project is released under the **MIT License**.
