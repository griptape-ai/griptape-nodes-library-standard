- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` put their options in a
  `Texture` group and a `Geometry` group. While `texture` is off, `pbr`, `texture_quality`,
  `texture_alignment` and the other texture options are hidden. With `texture` off the node now
  sends `pbr` off too. It used to send `pbr` on, which Tripo's docs say turns `texture` back on.
