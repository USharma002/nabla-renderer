# Gallery

<div class="render-gallery">
<figure>
  <a href="images/nabla_split.jpg"><img src="images/nabla_split.jpg" width="1920" height="640" alt="A blue metal nabla symbol in a studio, with its gradient image in the lower right half"/></a>
  <figcaption>Nabla · Render and gradient map</figcaption>
</figure>

<div class="row two">
<figure>
  <a href="images/teapot_split.jpg"><img src="images/teapot_split.jpg" width="1024" height="1024" loading="lazy" alt="A metal teapot, with its gradient image in the lower right half"/></a>
  <figcaption>Teapot · Render and gradient of a horizontal shift</figcaption>
</figure>
<figure>
  <a href="images/cbox_bunny.jpg"><img src="images/cbox_bunny.jpg" width="1024" height="1024" loading="lazy" alt="The Stanford bunny in a Cornell box"/></a>
  <figcaption>Cornell box with the Stanford bunny</figcaption>
</figure>
<figure>
  <a href="images/box_cubes.jpg"><img src="images/box_cubes.jpg" width="1024" height="1024" loading="lazy" alt="A red and a blue box on a rough metal floor"/></a>
  <figcaption>Box Cubes · Rough metal floor and wall</figcaption>
</figure>
<figure>
  <a href="images/planet_target.jpg"><img src="images/planet_target.jpg" width="1024" height="1024" loading="lazy" alt="Earth surrounded by mirrors"/></a>
  <figcaption>Earth between mirrors · The target of the <a href="guides/inverse-rendering.html#recover-a-texture">texture optimization</a></figcaption>
</figure>
</div>
</div>

## Gradient maps

Derivatives of the image. Red pixels get brighter, blue ones darker.
<figure>
<div class="switch">
<img alt="Bunny: shift" src="images/grad_bunny_shift.jpg"/>
<img alt="Bunny: red albedo" src="images/grad_bunny_albedo.jpg"/>
<img alt="Cube: shift" src="images/grad_cube_shift.jpg"/>
<img alt="Floor: roughness" src="images/grad_floor_roughness.jpg"/>
<img alt="Teapot: shift" src="images/grad_teapot_shift.jpg"/>
<img alt="Teapot: roughness" src="images/grad_teapot_roughness.jpg"/>
</div>
<figcaption>Moving an object changes the image along its silhouette, its shadow and its reflections. Changing a material changes the whole surface.</figcaption>
</figure>
