---
description: Generates a 3D model from one reference image using Tripo.
when_to_use: Use it when you have a picture of an object and want a 3D model of it.
---

## When to use it

Connect one image and Tripo builds a model from it. For better geometry from several angles, use [Tripo Multiview to 3D](TripoMultiviewTo3DGeneration.md). To start from text, use [Tripo Text to 3D](TripoTextTo3DGeneration.md).

The model is saved as GLB, or as FBX when `quad` is on. A preview image is saved next to it when Tripo provides one.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own Tripo 3D key (`TRIPO_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 600 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- Texturing and detailed quality settings can use more credits. The status message reports the credits Tripo charged when Tripo returns them.
- One image, PNG, JPEG or WEBP, up to 10 MB.

## Parameters

### image

Required.

### model_version

Which Tripo model to use. The node shows only the options that version supports and hides the rest.

| Version | Notes |
| --- | --- |
| P2 | Preview. Low-poly with quad mesh output. |
| P1 | Premium. Low-poly with stable topology. |
| H3.5 | Preview with limited access until Tripo's general release. Highest detail with geometry control. |
| H3 v3.1 (default) | High detail with geometry control. |
| H3 v3.0 | High detail with geometry control. |
| v1.4 | Legacy. Basic parameters only, with no texture options. |

The options sit in two groups on the node: **Texture** for `texture` and everything that depends on it, and **Geometry** for the shape options.

Which versions offer each option:

| Option | Versions |
| --- | --- |
| `texture`, `pbr`, `texture_quality`, `texture_alignment` | all except v1.4 |
| `texture_quality` set to `extreme` | all except H3.5 and v1.4 |
| `geometry_quality` | H3.5, H3 v3.1 and H3 v3.0 |
| `face_limit` | P1 and P2 |
| `quad` | P2 |
| `delight`, `orientation`, `model_seed`, `texture_seed` | all except v1.4 |
| `auto_size` | P1, P2, H3 v3.1 and H3 v3.0 |
| `smart_low_poly`, `generate_parts` | H3 v3.1 and H3 v3.0 |

### texture

Turns surface textures on or off. While it is off, `pbr`, `texture_quality`, `texture_alignment`, `delight`, `orientation` and `texture_seed` are hidden and are not sent, and the node sends `pbr` as off. Tripo's docs say it turns `texture` back on whenever `pbr` is on, so a hidden `pbr` is never left on.

### texture_quality

`standard`, `detailed` (HD textures) or `extreme` (8K textures). `detailed` and `extreme` cost more credits. H3.5 failed when probed with `extreme`, so it does not offer that choice there. Switching a node to H3.5 resets `extreme` to `standard`.

### texture_alignment

`original_image` lines the textures up with your image. `geometry` lines them up with the generated shape. It only matters when `texture` is on.

### delight

Removes lighting and shadows baked into your image from the texture, so the model can be lit freshly in a scene. Off by default.

### smart_low_poly

Builds clean, hand-made style topology with a low polygon count. Complex images can fail. Off by default.

### generate_parts

Splits the model into separate parts you can edit on their own. Tripo only does this without textures, so turn off `texture` first, or the run stops before the job is sent. It also can't be combined with `smart_low_poly`. Off by default.

### auto_size

Scales the model to its real-world size in meters, for game engines and AR. Off by default.

### orientation

`align_image` rotates the model to line up with your image. `default` leaves it as Tripo makes it. It only matters when `texture` is on.

### model_seed and texture_seed

Leave them at -1 for a random result. The same `model_seed` and input give the same mesh. Keep `model_seed` fixed and change `texture_seed` to re-texture the same mesh.

### enable_image_autofix

Hidden by default. Lets Tripo correct the input image before generating.

### face_limit

The maximum polygon count. 0 lets Tripo decide. On P2, the value must be 48 to 50,000 for triangles or 48 to 25,000 for quads. Any other value fails before the job is sent.

### quad

Makes a quad mesh and saves an FBX file instead of GLB. P2 only.

### output_file

Where the model is saved. The extension changes to match the real format, and the preview is saved beside it as `.webp`.
