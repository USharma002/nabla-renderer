# Camera

## Description

A pinhole camera, given by its position, the point it looks at, the vertical field of view in degrees and the resolution.

```python
from diff_render import Camera

camera = Camera(pos=[0, 1, 4], target=[0, 0, 0], fov=45, res=(640, 360))
camera.look_at(pos=[2, 1, 4], target=[0, 0, 0])
```

## Pixel filters

Each sample is one random ray per pixel, and a pixel is the average of its samples. How the rays spread around the pixel sets the filter:

| Filter | Rays | Used by |
|---|---|---|
| Box | `sample()`: uniform inside the pixel | `PathTracer`, `PRBPathTracer`, `RBPathTracer` |
| Gaussian | `sample_gaussian()`: \(\sigma = 0.5\) pixels | `ReparamPathTracer`, `WarpPathTracer` |

<div class="row">
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 372" aria-label="A grid of 5 by 5 pixels with the rays of the middle pixel spread evenly inside it. Below, the filter is flat and drops to zero at the pixel edges.">
  <path class="thin" d="M45 10 V240 M91 10 V240 M137 10 V240 M183 10 V240 M229 10 V240 M275 10 V240 M45 10 H275 M45 56 H275 M45 102 H275 M45 148 H275 M45 194 H275 M45 240 H275"/>
  <rect x="137" y="102" width="46" height="46" style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8"/>
  <path d="M165.7 136.1h0M173.6 145.4h0M171.0 144.4h0M138.3 123.4h0M180.4 131.9h0M178.4 107.2h0M158.6 113.3h0M162.0 128.4h0M137.6 112.0h0M149.9 144.2h0M172.2 109.3h0M173.7 108.4h0M165.4 107.8h0M137.1 142.1h0M146.6 111.9h0M182.2 142.1h0M150.3 146.2h0M161.8 133.2h0M146.4 145.3h0M168.8 146.5h0M178.1 115.7h0M153.6 109.6h0M143.7 105.0h0M150.9 129.7h0M137.2 133.2h0M152.5 116.3h0M174.7 124.1h0M151.5 124.1h0M169.4 104.6h0M181.9 103.1h0M171.5 140.9h0M137.8 138.2h0M153.8 128.6h0M137.4 104.1h0M145.3 145.9h0M146.0 136.8h0M179.8 145.3h0M152.8 118.3h0M161.1 137.7h0M142.0 136.4h0M173.7 141.5h0M138.7 145.5h0M141.2 117.7h0M165.1 144.2h0M152.6 144.5h0M162.1 116.4h0M151.6 110.2h0M140.6 108.8h0M168.7 147.8h0M144.4 104.2h0M182.4 126.5h0M155.7 112.9h0M164.3 140.0h0M158.0 121.4h0M139.6 144.1h0M138.5 124.7h0M175.6 108.0h0M170.7 145.7h0M166.0 138.2h0M141.9 122.0h0M143.9 140.9h0M150.6 122.8h0M183.0 141.2h0M181.9 122.9h0M159.5 135.6h0M159.0 115.4h0M155.6 108.7h0M154.3 147.5h0M181.2 130.8h0M160.0 117.6h0M141.1 114.5h0M173.0 141.9h0M153.6 138.2h0M172.6 134.0h0M167.5 136.9h0M153.7 134.4h0M149.9 124.3h0M172.4 133.8h0M150.5 145.5h0M166.9 128.7h0M137.5 127.2h0M148.5 132.9h0M158.3 139.6h0M166.8 138.7h0M153.0 131.6h0M170.9 140.1h0M153.1 140.8h0M177.0 133.7h0M181.9 146.0h0M160.8 126.3h0" style="stroke: var(--ink); stroke-width: 2.6; stroke-linecap: round"/>
  <path class="thin dash" d="M137 148 V345 M183 148 V345"/>
  <path d="M137 345 V283 H183 V345 Z" style="fill: var(--active)"/>
  <path class="acc" d="M45 345 H137 V283 H183 V345 H275"/>
  <path class="ln" d="M40 345 H280"/>
  <text class="muted" text-anchor="middle" x="68" y="363">−2</text><text class="muted" text-anchor="middle" x="114" y="363">−1</text><text class="muted" text-anchor="middle" x="160" y="363">0</text><text class="muted" text-anchor="middle" x="206" y="363">1</text><text class="muted" text-anchor="middle" x="252" y="363">2</text>
  <text x="193" y="289">jumps to 0</text>
</svg>
<figcaption>Box: every ray stays inside its pixel, evenly spread.</figcaption>
</figure>
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 320 372" aria-label="The same grid with Gaussian rays: dense in the middle pixel and thinning out into its neighbors, with circles at one, two and four sigma. Below, the filter is a smooth bell curve.">
  <path class="thin" d="M45 10 V240 M91 10 V240 M137 10 V240 M183 10 V240 M229 10 V240 M275 10 V240 M45 10 H275 M45 56 H275 M45 102 H275 M45 148 H275 M45 194 H275 M45 240 H275"/>
  <rect x="137" y="102" width="46" height="46" style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8"/>
  <circle class="dash" cx="160" cy="125" r="23" style="fill: none; stroke: var(--accent); stroke-width: 1.2"/>
  <circle class="dash" cx="160" cy="125" r="46" style="fill: none; stroke: var(--accent); stroke-width: 1.2"/>
  <circle class="dash" cx="160" cy="125" r="92" style="fill: none; stroke: var(--accent); stroke-width: 1.2"/>
  <path d="M167.2 113.1h0M106.5 132.7h0M153.3 90.4h0M177.6 157.8h0M125.0 105.5h0M130.1 141.2h0M165.0 93.2h0M154.0 92.8h0M162.9 129.6h0M145.4 104.9h0M153.7 110.1h0M191.3 133.4h0M163.9 150.7h0M165.1 130.7h0M168.4 143.3h0M174.7 128.3h0M141.2 142.6h0M133.3 108.0h0M173.9 115.3h0M159.3 125.5h0M144.3 135.0h0M165.6 115.1h0M181.7 130.0h0M186.2 142.8h0M144.6 149.4h0M189.3 117.1h0M122.9 145.7h0M133.6 92.2h0M173.8 142.2h0M131.5 112.9h0M216.5 113.5h0M141.3 150.3h0M208.6 125.3h0M149.9 120.6h0M180.1 149.6h0M185.1 104.5h0M139.7 134.3h0M155.8 140.9h0M115.2 167.2h0M210.2 94.8h0M158.1 155.9h0M95.4 126.5h0M150.0 146.6h0M94.0 128.4h0M141.3 127.7h0M151.5 116.9h0M153.3 149.0h0M178.6 89.5h0M156.3 124.2h0M176.9 117.7h0M161.1 165.1h0M170.2 140.0h0M141.6 191.2h0M128.9 130.0h0M133.7 104.9h0M187.9 150.6h0M147.8 161.9h0M145.4 149.3h0M141.0 121.4h0M143.5 144.7h0M128.0 104.5h0M159.9 131.3h0M182.0 112.3h0M113.9 111.4h0M160.7 121.1h0M138.4 113.9h0M135.7 98.4h0M182.4 111.1h0M142.3 139.3h0M174.8 167.4h0M169.3 108.1h0M164.4 117.7h0M127.7 139.5h0M163.6 106.5h0M191.5 164.5h0M135.0 117.0h0M146.9 148.6h0M148.6 118.2h0M198.2 142.5h0M167.0 109.9h0M139.0 90.1h0M159.1 119.8h0M223.7 124.3h0M194.1 135.8h0M168.5 168.3h0M191.6 115.2h0M184.1 152.2h0M176.6 115.6h0M149.9 116.6h0M172.6 145.2h0M190.9 133.7h0M152.0 132.6h0M168.3 128.1h0M158.6 94.9h0M191.4 160.3h0M150.4 147.5h0M128.9 127.0h0M121.8 163.6h0M157.5 117.6h0M151.1 115.3h0M183.1 110.4h0M138.8 104.9h0M143.0 119.3h0M160.1 107.4h0M178.5 145.7h0M148.4 137.2h0M176.1 158.9h0M139.6 94.9h0M155.2 116.6h0M167.1 132.1h0M162.2 155.8h0M113.3 130.8h0M165.8 105.5h0M159.1 119.4h0M164.5 131.2h0M136.2 73.6h0M172.2 135.9h0M128.7 71.9h0M187.2 157.8h0M140.4 150.5h0M151.6 139.6h0M141.6 150.8h0M174.9 142.2h0M134.1 90.3h0M122.0 141.9h0M115.4 120.1h0M132.4 111.3h0M130.1 148.0h0M170.2 127.1h0M175.0 128.8h0M112.1 130.7h0M198.9 125.1h0M179.9 108.5h0M131.2 138.9h0M180.8 140.1h0M167.2 136.2h0M143.2 139.7h0M187.3 163.7h0M157.0 142.3h0M156.9 138.3h0M143.3 126.9h0M165.2 122.3h0M180.4 116.6h0M143.8 93.9h0M184.5 116.3h0M154.4 115.0h0M151.3 108.0h0M179.3 156.8h0M175.2 127.4h0M174.7 132.9h0M183.0 121.2h0M151.7 145.3h0M154.7 150.3h0M152.5 88.4h0M160.8 138.7h0M192.0 112.5h0M130.0 139.0h0M222.5 127.5h0M161.5 117.0h0M182.7 131.6h0M188.9 123.1h0M143.6 147.5h0M169.2 129.4h0M110.9 127.7h0M210.8 142.8h0M176.3 130.4h0M181.5 133.5h0M145.2 134.7h0M178.6 131.2h0M166.3 123.9h0M145.6 124.2h0M137.1 120.4h0M156.2 133.9h0M149.4 122.1h0M117.8 95.0h0M170.1 169.2h0M155.8 123.9h0M136.1 113.5h0M144.2 109.2h0M191.6 105.8h0M141.3 131.2h0M167.0 167.4h0M155.7 135.6h0M161.4 115.2h0M143.6 164.3h0M170.6 131.0h0M174.9 133.7h0M138.5 113.7h0M176.0 131.5h0M194.1 135.6h0" style="stroke: var(--ink); stroke-width: 2.6; stroke-linecap: round"/>
  <text x="197" y="88" style="paint-order: stroke; stroke: var(--page); stroke-width: 4px">2σ</text><text x="229" y="56" style="paint-order: stroke; stroke: var(--page); stroke-width: 4px">4σ</text>
  <path class="thin dash" d="M137 148 V345 M183 148 V345"/>
  <path d="M68.0 345.0 L70.3 345.0 L72.6 345.0 L74.9 344.9 L77.2 344.9 L79.5 344.9 L81.8 344.8 L84.1 344.8 L86.4 344.7 L88.7 344.6 L91.0 344.5 L93.3 344.3 L95.6 344.0 L97.9 343.7 L100.2 343.3 L102.5 342.8 L104.8 342.2 L107.1 341.5 L109.4 340.6 L111.7 339.5 L114.0 338.3 L116.3 336.9 L118.6 335.2 L120.9 333.3 L123.2 331.2 L125.5 328.9 L127.8 326.4 L130.1 323.8 L132.4 320.9 L134.7 318.0 L137.0 315.0 L139.3 312.0 L141.6 309.1 L143.9 306.3 L146.2 303.7 L148.5 301.3 L150.8 299.3 L153.1 297.7 L155.4 296.5 L157.7 295.8 L160.0 295.5 L162.3 295.8 L164.6 296.5 L166.9 297.7 L169.2 299.3 L171.5 301.3 L173.8 303.7 L176.1 306.3 L178.4 309.1 L180.7 312.0 L183.0 315.0 L185.3 318.0 L187.6 320.9 L189.9 323.8 L192.2 326.4 L194.5 328.9 L196.8 331.2 L199.1 333.3 L201.4 335.2 L203.7 336.9 L206.0 338.3 L208.3 339.5 L210.6 340.6 L212.9 341.5 L215.2 342.2 L217.5 342.8 L219.8 343.3 L222.1 343.7 L224.4 344.0 L226.7 344.3 L229.0 344.5 L231.3 344.6 L233.6 344.7 L235.9 344.8 L238.2 344.8 L240.5 344.9 L242.8 344.9 L245.1 344.9 L247.4 345.0 L249.7 345.0 L252.0 345.0 Z" style="fill: var(--active)"/>
  <path class="acc" d="M68.0 345.0 L70.3 345.0 L72.6 345.0 L74.9 344.9 L77.2 344.9 L79.5 344.9 L81.8 344.8 L84.1 344.8 L86.4 344.7 L88.7 344.6 L91.0 344.5 L93.3 344.3 L95.6 344.0 L97.9 343.7 L100.2 343.3 L102.5 342.8 L104.8 342.2 L107.1 341.5 L109.4 340.6 L111.7 339.5 L114.0 338.3 L116.3 336.9 L118.6 335.2 L120.9 333.3 L123.2 331.2 L125.5 328.9 L127.8 326.4 L130.1 323.8 L132.4 320.9 L134.7 318.0 L137.0 315.0 L139.3 312.0 L141.6 309.1 L143.9 306.3 L146.2 303.7 L148.5 301.3 L150.8 299.3 L153.1 297.7 L155.4 296.5 L157.7 295.8 L160.0 295.5 L162.3 295.8 L164.6 296.5 L166.9 297.7 L169.2 299.3 L171.5 301.3 L173.8 303.7 L176.1 306.3 L178.4 309.1 L180.7 312.0 L183.0 315.0 L185.3 318.0 L187.6 320.9 L189.9 323.8 L192.2 326.4 L194.5 328.9 L196.8 331.2 L199.1 333.3 L201.4 335.2 L203.7 336.9 L206.0 338.3 L208.3 339.5 L210.6 340.6 L212.9 341.5 L215.2 342.2 L217.5 342.8 L219.8 343.3 L222.1 343.7 L224.4 344.0 L226.7 344.3 L229.0 344.5 L231.3 344.6 L233.6 344.7 L235.9 344.8 L238.2 344.8 L240.5 344.9 L242.8 344.9 L245.1 344.9 L247.4 345.0 L249.7 345.0 L252.0 345.0"/>
  <path class="ln" d="M40 345 H280"/>
  <text class="muted" text-anchor="middle" x="68" y="363">−2</text><text class="muted" text-anchor="middle" x="114" y="363">−1</text><text class="muted" text-anchor="middle" x="160" y="363">0</text><text class="muted" text-anchor="middle" x="206" y="363">1</text><text class="muted" text-anchor="middle" x="252" y="363">2</text>
  <text x="199" y="311">fades to 0</text>
</svg>
<figcaption>Gaussian: the rays spread into the neighboring pixels. The circles are at \(\sigma\), \(2\sigma\) and \(4\sigma\).</figcaption>
</figure>
</div>

The rays of one pixel, the blue square, and below them the filter along the horizontal axis, in pixels. With \(\sigma = 0.5\), a bit under half of the Gaussian rays land in their own pixel, which makes the image slightly softer.

### Gaussian filter

The offset from the pixel center is drawn in polar form, from two uniform numbers \(u_0\) and \(u_1\):

$$
r = \sigma \sqrt{-2 \ln(1 - u_0)}, \qquad \theta = 2 \pi u_1.
$$

The rays already follow the filter, so they are averaged without weights. The code cuts the filter off at \(4\sigma\), which leaves out 0.03% of it.

<div class="row">
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 300 225" aria-label="A ray offset is drawn as a radius r and an angle theta around the pixel center. Three circles split the plane into four parts that each receive a quarter of the rays.">
  <rect x="100" y="56" width="100" height="100" style="fill: var(--active); stroke: var(--accent); stroke-width: 1.8"/>
  <circle class="dash" cx="150" cy="106" r="37.9" style="fill: none; stroke: var(--muted); stroke-width: 1.2"/>
  <circle class="dash" cx="150" cy="106" r="58.9" style="fill: none; stroke: var(--muted); stroke-width: 1.2"/>
  <circle class="dash" cx="150" cy="106" r="83.3" style="fill: none; stroke: var(--muted); stroke-width: 1.2"/>
  <path class="ln" d="M150 106 H190" style="stroke: var(--muted)"/>
  <path class="ln" d="M174 106 A24 24 0 0 0 169.7 92.2"/>
  <path class="ln" d="M150 106 L203.7 68.4" marker-end="url(#dg-arrow)"/>
  <circle cx="150" cy="106" r="3"/>
  <circle cx="207.0" cy="66.1" r="5" style="fill: var(--accent)"/>
  <text class="m" x="180" y="75">r</text>
  <text class="m" x="180" y="101">θ</text>
  <text x="216" y="60" style="paint-order: stroke; stroke: var(--page); stroke-width: 4px">ray</text>
  <text class="muted" text-anchor="middle" x="136" y="130">¼</text><text class="muted" text-anchor="middle" x="122" y="150">¼</text><text class="muted" text-anchor="middle" x="109" y="168">¼</text><text class="muted" text-anchor="middle" x="96" y="187">¼</text>
</svg>
<figcaption>Drawing one offset. Each circle encloses another quarter of the rays; the last quarter falls outside.</figcaption>
</figure>
<figure class="diagram">
<svg class="dg" role="img" viewBox="0 0 300 225" aria-label="A Gaussian filter curve. A ray drawn at x moves to x prime, further from the pixel center, where the filter value is lower.">
  <path d="M6.6 178.8 L10.0 178.3 L13.4 177.8 L16.8 177.0 L20.2 176.1 L23.6 174.9 L27.0 173.4 L30.4 171.6 L33.8 169.3 L37.2 166.6 L40.6 163.4 L44.0 159.6 L47.4 155.2 L50.8 150.2 L54.2 144.5 L57.6 138.2 L61.0 131.1 L64.4 123.5 L67.8 115.4 L71.2 106.7 L74.6 97.8 L78.0 88.7 L81.4 79.6 L84.8 70.7 L88.2 62.2 L91.6 54.3 L95.0 47.2 L98.4 41.1 L101.8 36.1 L105.2 32.5 L108.6 30.3 L112.0 29.5 L115.4 30.3 L118.8 32.5 L122.2 36.1 L125.6 41.1 L129.0 47.2 L132.4 54.3 L135.8 62.2 L139.2 70.7 L142.6 79.6 L146.0 88.7 L149.4 97.8 L152.8 106.7 L156.2 115.4 L159.6 123.5 L163.0 131.1 L166.4 138.2 L169.8 144.5 L173.2 150.2 L176.6 155.2 L180.0 159.6 L183.4 163.4 L186.8 166.6 L190.2 169.3 L193.6 171.6 L197.0 173.4 L200.4 174.9 L203.8 176.1 L207.2 177.0 L210.6 177.8 L214.0 178.3 L217.4 178.8 L220.8 179.1 L224.2 179.4 L227.6 179.5 L231.0 179.7 L234.4 179.8 L237.8 179.8 L241.2 179.9 L244.6 179.9 L248.0 179.9 V180 H6.6 Z" style="fill: var(--active)"/>
  <path class="acc" d="M6.6 178.8 L10.0 178.3 L13.4 177.8 L16.8 177.0 L20.2 176.1 L23.6 174.9 L27.0 173.4 L30.4 171.6 L33.8 169.3 L37.2 166.6 L40.6 163.4 L44.0 159.6 L47.4 155.2 L50.8 150.2 L54.2 144.5 L57.6 138.2 L61.0 131.1 L64.4 123.5 L67.8 115.4 L71.2 106.7 L74.6 97.8 L78.0 88.7 L81.4 79.6 L84.8 70.7 L88.2 62.2 L91.6 54.3 L95.0 47.2 L98.4 41.1 L101.8 36.1 L105.2 32.5 L108.6 30.3 L112.0 29.5 L115.4 30.3 L118.8 32.5 L122.2 36.1 L125.6 41.1 L129.0 47.2 L132.4 54.3 L135.8 62.2 L139.2 70.7 L142.6 79.6 L146.0 88.7 L149.4 97.8 L152.8 106.7 L156.2 115.4 L159.6 123.5 L163.0 131.1 L166.4 138.2 L169.8 144.5 L173.2 150.2 L176.6 155.2 L180.0 159.6 L183.4 163.4 L186.8 166.6 L190.2 169.3 L193.6 171.6 L197.0 173.4 L200.4 174.9 L203.8 176.1 L207.2 177.0 L210.6 177.8 L214.0 178.3 L217.4 178.8 L220.8 179.1 L224.2 179.4 L227.6 179.5 L231.0 179.7 L234.4 179.8 L237.8 179.8 L241.2 179.9 L244.6 179.9 L248.0 179.9"/>
  <path class="ln" d="M4 180 H296"/>
  <path class="ln dash" d="M135.8 180 V62.2" style="stroke: var(--muted)"/>
  <path class="ln dash" d="M163.0 180 V131.1"/>
  <path class="ln" d="M141.8 166 H161.0" marker-end="url(#dg-arrow)"/>
  <circle cx="135.8" cy="62.2" r="5" style="fill: var(--muted)"/>
  <circle cx="163.0" cy="131.1" r="5" style="fill: var(--accent)"/>
  <text x="148" y="64"><tspan class="m">f</tspan>(<tspan class="m">x</tspan>) drawn here</text>
  <text x="175" y="133"><tspan class="m">f</tspan>(<tspan class="m">x′</tspan>) moved here</text>
  <text class="m" text-anchor="middle" x="136" y="198">x</text>
  <text class="m" text-anchor="middle" x="163" y="198">x′</text>
  <text class="muted" text-anchor="middle" x="76" y="198">pixel center</text>
  <path class="thin" d="M112 180 V30"/>
</svg>
<figcaption>A ray that moves away from the center counts less.</figcaption>
</figure>
</div>

The last two integrators move the rays along with the scene. A box filter would drop a ray at the pixel edge, and that jump has no usable derivative. The Gaussian changes smoothly, so the moved ray gets the weight

$$
w = \frac{f(x')}{f(x)}.
$$

The ray does not actually move in the image, so \(w = 1\), but its derivative is not zero. `gaussian_filter_weight()` computes it, including the change from pixel area to solid angle.

## Reference

`diff_render/camera.py`, `diff_render/ray.py` · API: [`Camera`](../api/camera.md#api-Camera), [`Ray`](../api/camera.md#api-Ray)
