# Benchmarks

## Description

Time and peak memory for one image with its gradient: the albedo of the red cube in Box Cubes, at 512×512 and depth 3, on an RTX 3060 Laptop GPU.

<figure class="plot">
<img class="only-light" alt="Bar charts of peak memory and time for AD, PRB and RB" src="../images/benchmark_light.svg"/>
<img class="only-dark" alt="Bar charts of peak memory and time for AD, PRB and RB" src="../images/benchmark_dark.svg"/>
<figcaption>Peak memory and time by number of samples per pixel.</figcaption>
</figure>

| Samples | [AD](../integrators/path.md) | [PRB](../integrators/prb.md) | [RB](../integrators/rb.md) |
|---|---|---|---|
| 16 | 727 MB, 1.5 s | 173 MB, 3.0 s | 178 MB, 2.4 s |
| 64 | 2,563 MB, 6.2 s | 317 MB, 12.2 s | 178 MB, 9.7 s |
| 128 | 5,009 MB, 12.6 s | 509 MB, 24.9 s | 178 MB, 19.0 s |

At 128 samples, path replay needs 10 times less memory than autodiff and radiative backpropagation 28 times less. They take 2.0 and 1.5 times as long. With longer paths, radiative backpropagation becomes the slowest, since its time grows with the square of the depth.

## Reproducing

```powershell
python tests/benchmark.py
```
