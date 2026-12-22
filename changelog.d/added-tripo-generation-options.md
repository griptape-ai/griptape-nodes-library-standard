- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` have new options. `delight`
  removes baked-in lighting from the texture, `smart_low_poly` builds clean low-poly topology,
  `generate_parts` splits the model into separate parts, `auto_size` scales it to real-world
  meters, and `model_seed` and `texture_seed` make a result repeatable. The image and multiview
  nodes also have `orientation`. Each option shows only on the model versions that support it,
  and `generate_parts` needs `texture` and `pbr` turned off.
  [#1160](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1160)
