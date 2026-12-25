# Gallery

Slide over an image to compare the render with its gradients. Red pixels get brighter as the parameter grows, blue ones darker.

<div class="row wide">
<figure>
<div class="compare" data-start="0.5 0.7">
<img alt="Render" src="images/teapot_base.jpg"/>
<img class="pale" alt="Shift" src="images/grad_teapot_shift.jpg"/>
<img class="pale" alt="Roughness" src="images/grad_teapot_roughness.jpg"/>
</div>
<figcaption>Metal teapot: moving it sideways, and making it rougher</figcaption>
</figure>
<figure>
<div class="compare" data-start="0.4 0.57">
<img alt="Render" src="images/cbox_bunny.jpg"/>
<img class="pale" alt="Shift" src="images/grad_bunny_shift.jpg"/>
<img class="pale" alt="Red albedo" src="images/grad_bunny_albedo.jpg"/>
</div>
<figcaption>Stanford bunny: moving it sideways, and making it redder</figcaption>
</figure>
<figure>
<div class="compare" data-start="0.32 0.75">
<img alt="Render" src="images/box_cubes.jpg"/>
<img class="pale" alt="Cube shift" src="images/grad_cube_shift.jpg"/>
<img class="pale" alt="Floor roughness" src="images/grad_floor_roughness.jpg"/>
</div>
<figcaption>Box Cubes: moving the red cube, and making the floor rougher</figcaption>
</figure>
<figure>
<div class="compare">
<img alt="Initial" src="images/planet_initial.jpg"/>
<img alt="Result" src="images/planet_final.jpg"/>
<img alt="Target" src="images/planet_target.jpg"/>
</div>
<figcaption>Planet: its texture, <a href="guides/inverse-rendering.html#recover-a-texture">optimized</a> from Mars to Earth</figcaption>
</figure>
</div>

Moving an object changes the image along its silhouette, its shadow and its reflections. Changing a material changes the whole surface.
