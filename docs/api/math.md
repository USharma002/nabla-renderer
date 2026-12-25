# Math API

## diff_render.utils.**dot**(a, b) <span class="src">utils.py</span> { #api-dot .api data-toc-label="dot" }

Dot product along the last dimension, which is kept with size 1.

## diff_render.utils.**normalize**(x, eps=1e-20) <span class="src">utils.py</span> { #api-normalize .api data-toc-label="normalize" }

Scales vectors to length 1.

## *class* diff_render.frame.**Frame**(n) <span class="src">frame.py</span> { #api-Frame .api data-toc-label="Frame" }

Local coordinate frame around a normal, which becomes the z axis.

*field* **n, tangent, bitangent** : (..., 3)
:   The three axes

**to_world**(v) → (..., 3)
:   Local to world space

**to_local**(v) → (..., 3)
:   World to local space

## diff_render.vmf.**vmf_sample**(mean_dir, kappa) <span class="src">vmf.py</span> { #api-vmf_sample .api data-toc-label="vmf_sample" }

Samples directions from a von Mises–Fisher distribution, a Gaussian-like lobe on the sphere.

- **Parameter** `mean_dir` ((..., 3)): Centre of the lobe
- **Parameter** `kappa` (float): Concentration. Larger is narrower.
- **Returns** → Tensor (..., 3)

## diff_render.vmf.**vmf_normalization**(kappa) <span class="src">vmf.py</span> { #api-vmf_normalization .api data-toc-label="vmf_normalization" }

Constant c of the density c exp(κ (cos θ − 1)).
