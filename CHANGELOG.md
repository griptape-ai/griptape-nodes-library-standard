# Changelog

All notable changes to the Griptape Nodes Standard Library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and each version is
the `library_version` in `griptape_nodes_library.json`.
**Breaking** marks a change that can stop a saved workflow from working without edits.

## [Unreleased]

<!-- Entries go in changelog.d/, one file each. See changelog.d/README.md. -->

## [0.95.0] - 2026-12-23

### Added

- `HappyWan Video Generation` generates video with Alibaba's HappyWan models through the Griptape
  model proxy. One node covers text to video, first and last frame, and reference to video from
  up to 50 images, 10 videos and 10 audio clips, plus editing and extending a video (**Task Type**
  `edit` or `extend`). Videos run 2 to 45 seconds, or -1 to let the model choose the length,
  at 480P, 720P or 1080P. The `happywan-prime` model is faster and also renders 4K, in SDR or HDR. `return_last_frame` adds
  the video's final frame as an image output.
- `Kling Text to Video Generation` and `Kling Image to Video Generation` have a **Model** option for
  Kling 4.5, which Kling offers as a preview. It makes clips of 3 to 45 seconds at 480p or 1080p, and
  image to video takes a start frame and an optional end frame. Kling v3 stays the default.
  [#1205](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1205)
- `MiniMax H3 Video Generation` generates video with MiniMax H3, H3 Highspeed and H3 Lite through the
  Griptape model proxy. One node covers text to video, first and last frame, and references of up to
  9 images, 3 videos and 3 audio clips. Videos run 4 to 15 seconds with generated audio, at up to 2K
  with MiniMax H3 and up to 768P with Highspeed and Lite.
  [#1196](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1196)
- `Google Nano Banana Image Generation` offers Nano Banana 3 (`gemini-nano-banana-3`) as a
  `model`, with sizes up to 8K, a `transparent_background` toggle and a `thinking_level`. Its
  `task` splits an input image into layers or returns each of its objects as a separate image,
  in `all_images` on a transparent background.
  [#1198](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1198)
- `Replace Audio` puts a new soundtrack on a video. Add one or more items to `Audio (or Video)`:
  each is an audio file, or a video whose audio track is used. Several items are layered, and each
  starts at its own `Start Frame`. The picture is unchanged and the result keeps the video's
  length: audio that runs past the end is trimmed and audio that stops short is followed by
  silence. The `stretch_audio` option in the advanced group time-stretches each item to fit from
  its start frame to the end of the video instead, keeping its pitch.
  [#1193](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1193)
- `Seedance 2.5 and 2.6 Video Generation` has a **Model** option for Seedance 2.5 Flash, a faster,
  cheaper model. With Flash selected, resolution is 480p or 720p, references are capped at 10
  images, 5 videos and 5 audio clips, and only Normal mode is offered. Seedance 2.5 stays the
  default.
  [#1143](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1143)
- `Seedance 2.5 and 2.6 Video Generation` has a new **Model** option for Seedance 2.6. Seedance 2.5
  stays the default. Seedance 2.6 costs about 10% more per token than Seedance 2.5 at every
  resolution, supports 720p, 1080p, and 4k (no 480p), and, like Flash, has no Draft or Final mode.
  [#1220](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1220)
- `Topaz Hyperion` converts an SDR video to HDR with Hyperion 3 HDR, or raises an 8-bit video to
  10-bit or 12-bit with Hyperion 3 Bit-Depth. `output_format` saves H.265, ProRes 422 HQ or
  ProRes 4444 XQ.
  [#1202](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1202)
- `Topaz Video Upscale` offers Starlight 2.7, with output up to 4096 pixels on each side and its
  own `sharpness_level` from 1 to 5. New nodes use it by default. Saved workflows keep their model.
  [#1202](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1202)
- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` have a new `extreme` choice
  for `texture_quality`, which asks Tripo for 8K textures. It costs more credits than `detailed`.
  H3.5 does not take it, so the choice is hidden there and a node switched to H3.5 goes back to
  `standard`.
  [#1225](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1225)
- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` have new options. `delight`
  removes baked-in lighting from the texture, `smart_low_poly` builds clean low-poly topology,
  `generate_parts` splits the model into separate parts, `auto_size` scales it to real-world
  meters, and `model_seed` and `texture_seed` make a result repeatable. The image and multiview
  nodes also have `orientation`. Each option shows only on the model versions that support it,
  and `generate_parts` needs `texture` and `pbr` turned off.
  [#1160](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1160)

### Changed

- The Amazon Bedrock, Anthropic, Cohere, Grok, Groq, NVIDIA NIM and OpenAI Prompt nodes offer their
  providers' current models, and new nodes start on one. A workflow saved with a model the provider
  has shut down loads with a replacement. New Amazon Bedrock Prompt nodes allow 8192 output tokens
  instead of 100.
  [#1223](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1223)
- `Seedance 2.5 Video Generation` is now labeled `Seedance 2.5 and 2.6 Video Generation`, since the
  node also offers Seedance 2.6. Saved workflows are unaffected; only the editor label changed.
  [#1220](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1220)
- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` put their options in a
  `Texture` group and a `Geometry` group. While `texture` is off, `pbr`, `texture_quality`,
  `texture_alignment` and the other texture options are hidden. With `texture` off the node now
  sends `pbr` off too. It used to send `pbr` on, which Tripo's docs say turns `texture` back on.

### Fixed

- **Agent**: an Anthropic provider picked in the `provider` dropdown runs through Anthropic's
  native API. Every run with one failed with `Error code: 404`, since the request went to an
  OpenAI-style path Anthropic doesn't serve.
  [#1221](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1221)
- Agents and other LLM nodes using an OpenAI Prompt node can now use tools and an output schema with
  GPT-5.6 and GPT-6 models. OpenAI doesn't store these requests, and a Max Tokens below 16 is raised
  to 16.
- `Seedance 2.5 and 2.6 Video Generation` asks for a prompt before a Text to Video run is submitted.
  An empty prompt was sent to the provider.
- **Workflow Node**: a saved workflow that runs another workflow through this node loads again on
  engine 0.121.0. The node was replaced by an error placeholder and the workflow could not run. An
  input of the inner workflow that shares a name with one of the node's own parameters or groups,
  such as `Status`, is not shown on the node and keeps the value saved in the inner workflow.
- **Workflow Node** can be added when there are no workflows it could run yet. It was replaced by an
  error placeholder.

### Security

- **ScrapeWeb** and the **WebScraper** tool only fetch public HTTP(S) addresses. A URL, or a
  redirect, that points at a private, loopback, or link-local address (such as a cloud metadata
  endpoint) now fails with "can't access URL".

## [0.94.0] - 2026-12-15

### Added

- LTX Alpha Gen takes up to five rough subject masks, with their frame times, to choose which subject
  to matte (AlphaGen V2). Masks are sent as greyscale PNG, with transparent areas as black.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- LTX Layout to Render can use your own LTX Studio key through **API Key Provider**, like the other LTX
  nodes. It checks the prompt (5,000 characters) and each keyframe strength (0 to 1) before uploading.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- LTX Layout to Render renders a 3D layout, such as a clay render or viewport playblast, in the look
  of a reference image, keeping the layout's camera, motion and framing. Up to three keyframe images
  guide specific moments.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` offer Tripo's H3.5 model
  in `Model Version`, with texture and `Geometry Quality` controls. H3.5 is a preview with
  limited access until Tripo's general release; without access, a run fails with an error saying
  it isn't available yet.

### Changed

- **Breaking:** `LTX Shot Edit` refuses a keyframe list that is connected as a whole and also has rows
  set by hand, or that holds a single value where a list belongs, and the run stops with a message. The
  rows were appended to the connected list with blank ones dropped, which could pair an image with
  another one's time or strength. Use a connected list or rows, not both. A row wired to a list now
  fills that row and the next ones in place. `LTX Layout to Render` and `LTX Alpha Gen` follow the same
  rule.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- "Publish to Folder" now remembers the output directory on a hidden `Folder Configuration` node
  that it adds to the workflow on the first publish, and saves the workflow so the directory is
  kept. Workflows published before this still open the dialog on their old directory. Needs engine
  0.116.0 or later.
  [#5179](https://github.com/griptape-ai/griptape-nodes-engine/issues/5179)
- `Topaz Video Upscale` no longer has the `realism` input. Topaz removed it from Astra 2, so the
  slider did nothing. A saved workflow that sets or connects `realism` logs a failed request for it
  when it loads and otherwise loads and runs as before. A connection to `realism` is dropped, so
  remove the node that fed it.
  [#805](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/805)

### Fixed

- LTX Alpha Gen rejects a video with a short side under 480 pixels before submitting it, since LTX
  refuses it.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- LTX Layout to Render, Shot Edit and Compositing check a video that arrives inline (as a data URI)
  against LTX's limits, as they do a video from a file. The inline video was too long for ffprobe's
  command line, so the checks were skipped without a message. It is now read from a temporary file that
  is removed afterwards.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- The LTX nodes that take keyframe images accept an image exactly 1% wider or narrower than the video,
  such as 1616x900 against 1600x900, which a rounding error in the check used to reject.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
- Seedance Video Generation explains a private-asset registration that the provider's content
  moderation rejected, naming which reference (e.g. reference image 2) to replace, with the
  provider's error code and request ID as fields.
  [#1186](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1186)

## [0.93.0] - 2026-12-10

### Added

- `Agent` and `Griptape Cloud Prompt` offer Amazon Ergo 1.0 through Griptape Cloud.
- `Display` shows any input and picks the viewer from what is connected: image, video, audio, 3D,
  dictionary, text, or a list. Lists appear as a thumbnail grid with the column count and
  fullscreen controls of `Select From Grid`. A list that contains lists shows each inner item as its
  own cell, and a `Flatten` checkbox in the toolbar turns that off to show each inner list as one
  card. Other types show as JSON. When an image, video, 3D model or text arrives, the node resizes to fit
  it, the way a dropped file does. It passes the value through on its output.
- Math Expression can output `bool`, so comparisons like `a > b` give true or false, and it has
  execution in/out pins for use in control flow.
  [#938](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/938)
- New `ModelArk Asset Library` node browses, previews and deletes the private assets in your own
  ModelArk account, including ones made in the ModelArk console. Pick one to feed it straight into
  `Seedance 2.0 Video Generation` or `Seedance 2.5 Video Generation` without re-registering it.
- `Google Nano Banana Image Generation` offers Nano Banana 2.1 (`gemini-nano-banana-2.1`) as a
  `model`, with 1K, 2K and 4K sizes, the 1:4, 4:1, 1:8 and 8:1 aspect ratios, and Google Image
  Search grounding.
  [#929](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/929)
- `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation` get an **Auto-Register
  References** setting, shown when **API Key Provider** is on. Off (default), a private-asset
  reference must already be registered in your ModelArk account or the run stops before it starts.
  On, the node registers it for you, adding a new asset on every run.
- `Seedance Human Reference Asset` gets an **API Key Provider** toggle that registers the media in
  your own ModelArk account and outputs the registered asset. Re-running with the same media and
  settings reuses it. `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation` accept
  these references when their **API Key Provider** setting matches.
- `Select From Grid` and `Display` have a copy button in the grid toolbar that copies the items as
  text, one per line, or only the selected items when there is a selection. In the `List` layout
  each row also has its own copy button on hover.
- `Select From Grid` has a `List` layout next to `Grid` and `Masonry`, which shows one line of text
  per item: the path for images, video and audio, the JSON for a dictionary, and the text itself
  for strings. `Display` uses the same widget for lists.

### Changed

- `Agent`, `Griptape Cloud Prompt`, `Describe Image`, and `MCP Task` default to Claude Haiku 5.5.
  `MCP Task` now offers it too. A node already saved keeps its model. `Transcribe Audio` with no
  agent connected hands its output agent the default model when it runs, so a saved workflow that
  feeds that agent onward moves from Claude Sonnet 5 to Claude Haiku 5.5.
- The library now requires Griptape Nodes engine 0.114.1 or later.
- **API Key Provider** on Seedance and Seedream nodes now reads "BytePlus ModelArk" instead of
  "ByteDance Seed", and links to the ModelArk API key page. `SEED_API_KEY` is unchanged.

### Deprecated

- Kling Video Extension is deprecated. Kling no longer serves video extension through Griptape
  Cloud, so the node can no longer run. Saved workflows that use it still load; to extend a clip,
  use LTX Video Extend, or Kling Omni Video Generation with the clip as a reference video.

### Removed

- OpenAI Prompt's declared models no longer include `o3`, `o4-mini`, `o3-mini` or `o1`, which
  OpenAI no longer serves.
- Agent, Griptape Cloud Prompt, Describe Image and MCP Task no longer offer `o4-mini`,
  `gpt-5.2-chat` or `gemini-3.5-flash`, which Griptape Cloud no longer serves. Saved workflows
  that use them load as `gpt-5-mini`, `gpt-5.2` and `gemini-3.6-flash`.
- Agent, Griptape Cloud Prompt and Describe Image no longer offer `o3`, `o3-mini` or `o1`, which
  Griptape Cloud no longer serves. Saved workflows that use `o3` or `o1` load as `gpt-5`, and
  `o3-mini` loads as `gpt-5-mini`. Requires engine 0.114.1.
- OpenAI Image Generation, Generate Image and Griptape Cloud Image no longer offer GPT Image 1,
  GPT Image 1 Mini or GPT Image 1.5, which are retired and failed with a 404. Saved workflows that
  used one load on `gpt-image-2`, and a saved `transparent` background loads as `auto`. Generate
  Image and Griptape Cloud Image now default to `gpt-image-2`.
  [#1139](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1139)
- Kling Text to Video Generation loads a saved `kling-v1` as `kling-v2-6`.
- `Tripo Text to 3D`, `Tripo Image to 3D` and `Tripo Multiview to 3D` no longer offer H2 v2.5, which
  Tripo has retired. A saved workflow set to H2 v2.5 or v2.0 now loads on H3 v3.1 instead of failing.

### Fixed

- **Breaking:** `Load Image`, `Load Video`, `Load Audio` and `Load 3D` keep macros such as `{outputs}`
  in their **File Path or URL** output after a run, so a saved workflow no longer stores an absolute
  path. Nodes wired to **File Path or URL** now receive the macro, including any workflow variables in
  it, instead of the absolute path. If one needs the absolute path, put `Resolve Macro Path` in
  between. Changing a variable used in the path no longer re-runs the loader on its own.
  [#704](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/704)
- **Breaking:** Open Ai Prompt offers a fixed `model` list, so it can be added and saved workflows
  load without a working OpenAI key or network. A saved workflow whose model isn't on the list
  keeps it, and the run fails before it starts with an error naming that model; pick a model from
  the list to fix it. Models your license does not permit are flagged, and the run fails if one is
  selected. Requires engine 0.114.0.
  [#529](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/529)
- Anthropic Prompt no longer fails with a `top_p` error on Claude models such as Sonnet 4.6 and
  Haiku 4.5.
  [#1171](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1171)
- Create Dictionary's `keys` input accepts plain list outputs, such as those from Split Text and
  Create List.
  [#1175](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1175)
- The `Fill in the Story` template runs to completion: its `Execute Python` node assigns `result`.
  [#1153](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1153)
- Load Text run with no `path`, for example when an upstream node outputs nothing, fails with an
  error saying no file path was provided, instead of `'NoneType' object is not subscriptable`.
  [#977](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/977)
- LTX Video Alpha Generation checks the frame limit for the video's resolution (3,072 frames up to
  1080p, 2,800 up to 1440p, 720 above that) and a minimum of 1 fps, so clips LTX would reject fail
  before upload. Its price hint now shows LTX's current rates, and it reads only the
  `matte_video_url` and `cutout_video_url` result fields.
  [#1178](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1178)
- `LTX Image to Video Generation` uploads `Input Image` and `Last Frame Image` to Griptape Cloud
  so LTX fetches them by URL, and no longer fails during polling on images over LTX's 7 MB inline
  limit. Images over 15 MB, or not PNG, JPEG or WEBP, are rejected before submitting, as is an image
  over 7 MB when the upload can't run.
  [#1010](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1010)
- Agent and Describe Image drop every connection the new output type can't feed when the output
  switches between text and JSON, rather than leaving some of them connected.
  [#939](https://github.com/griptape-ai/griptape-nodes-library-standard/pull/939)
- Rename File and Move Files with `overwrite` on no longer delete the existing destination before
  the move. If the move fails, the destination is left as it was. Move Files' description no longer
  says it copies and deletes, and its always-empty `copied_paths` output is gone; use `moved_paths`.
  A saved workflow that connected `copied_paths` loses that connection when it opens.
  [#1031](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1031)
- Seedance 2.5 Video Generation renders a Final from a Draft whose reference media was uploaded from
  a local file. The Draft deleted those uploads when it finished, so some of its Finals failed with
  `InvalidParameter: Bad Request`. A Draft that does not fail now keeps them in your Griptape Cloud
  bucket, including one recovered with Refresh after it timed out.
  [#1148](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1148)
- `Select From Grid` shows an item that is itself a list as one line of JSON, with images, video and
  audio shown as their paths, instead of the Python representation of the artifacts.

## [0.92.1] - 2026-12-02

### Added

- `Create Bounding Box` lets you draw and adjust a box on a canvas, using a connected image as the
  background and optionally matching the canvas to its size. The coordinates update as you edit and
  are ready to use in prompts or `Add Bounding Boxes`. The box turns red when its coordinates are
  invalid for the current canvas, and connected outputs keep their last valid values until the box
  is valid again.
- `Questions (JEV)` asks several questions about the same text and images in one JEV call, so the
  context is billed once. Add questions with `+ Yes/No`, `+ Pick One` or `+ Rate`, or connect
  `Yes/No Question (JEV)`, `Pick One Question (JEV)` or `Rate Question (JEV)` nodes. `answers` holds
  each answer under the question's `Name`; `details` adds probabilities and confidence.
  [#743](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/743)
- The JEV question nodes accept JSON in their question text, `Yes means` and `No means`, Pick One
  option descriptions and Rate levels. A JSON object or array reaches JEV as a structured value, so a
  Pick One option can carry a rubric such as `Lighting: {"what": ..., "not_for": ...}` that sharpens
  the line between options. Plain text and invalid JSON are sent as text, as before.
  [#1026](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1026)
- `Kling Text to Video`, `Kling Image to Video` and `Kling Omni Video` offer `4k` for Kling 4.0,
  and a **dynamic_range** option for HDR at 1080p and 4k, for an extra per-second fee. Kling 4.0
  Flash stays 720p.
  [#996](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/996)
- `LTX Video Compositing` and `LTX Shot Edit` run LTX's new VFX endpoints. Compositing blends an
  element placed over background footage into the shot, and Shot Edit carries the edits from up to
  three edited still frames across a clip.
  [#1147](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1147)
- OpenAI Image Generation offers `xhigh` and `max` for `quality` on the GPT Image 2.5 and 2.6
  models. GPT Image 1, 1.5 and 2 still offer `low`, `medium` and `high`, and switching to one of
  them from `xhigh` or `max` sets `quality` to `high`.
  [#1017](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1017)

### Changed

- **Breaking:** `Json Replace` and `Yaml Replace` fail with an error naming the path when it runs
  into a value that is not a mapping, list or null, such as `a.b` on `a: 1`, or when a part has
  more than one list index, such as `a[0][1]`. They used to pass the input through unchanged, or
  write to a key named `a[0]`. Fix the path, or the input, to match the data.
  [#1033](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1033)

### Fixed

- **Breaking:** Crop Video fails before the run when the crop size is 0, including at its default
  settings, instead of re-encoding the full frame. A `crop_size` that isn't a preset or a
  `WIDTHxHEIGHT` size above 0 fails the same way. A saved workflow that relied on the full frame
  now stops at this node: set `custom_width` and `custom_height` above 0, drag a crop area in the
  editor, or choose a `crop_size` preset.
  [#1041](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1041)
- **Breaking:** Extend Canvas `upscale_factor` scales the image and the custom margins along with
  the canvas, so the image fills the same share of the result at every factor. Saved workflows with
  a factor other than 1 give a different image: the image is larger above 1 and smaller below 1. To
  keep the image at its original size, set the factor to 1, choose `custom`, and set the margins to
  the space you want around the image. `upscale_factor` must be greater than 0, and the
  `canvas_mask` tooltip says the extended area is white, or transparent on a transparent background.
  [#1065](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1065)
- **Breaking:** `Image Blend Compositor` saves in its `output_format` instead of always PNG. The
  default `auto` keeps the base image's format, or PNG when that format can't be written, so a JPEG
  base image now gives a JPEG output with transparency flattened onto white. Set `output_format` to
  `PNG` to keep the old output.
  [#1060](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1060)
- **Breaking:** To JSON and JSON Input output the parsed object, list or value instead of JSON text,
  and fail with an error when the input text isn't JSON instead of outputting an empty string. Blank
  text gives an empty value. Display JSON outputs an object for malformed JSON it repairs, shows
  plain text as YAML, and fails with an error when the text is neither. A workflow that passed the
  text output on as text needs a To Text node after it.
  [#1071](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1071)
- **Breaking:** Math Expression with five or more variables reads `e` as the `e` variable, not
  Euler's number. A saved workflow that uses `e` for Euler's number with five or more variables
  now gets the variable's value; write `exp(1)` instead.
  [#1080](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1080)
- **Breaking:** `Qwen Image Edit` refuses to run with more than three images connected to
  `Images to Edit`, the most `qwen-image-3.0` accepts. A saved workflow with four to six images
  stops before the run; disconnect the extras to run it again.
  [#1052](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1052)
- **Breaking:** `Random Text` with empty `input_text` and `selection_type` set to `character` or
  `word` follows `seed`, so the same seed gives the same result. Workflows that relied on a new value
  each run should turn on `randomize_seed`.
  [#1074](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1074)
- **Breaking:** `Rodin 3D Generation` fails before the run when **Bounding Box** isn't three whole
  numbers from 1 to 2048. Before, decimals were rounded down and other input was dropped without a
  message. A saved workflow with a decimal or malformed box now stops with an error: enter three
  whole numbers such as `100,200,300`.
  [#1049](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1049)
- **Breaking:** `Rodin 3D Generation` fails before the run when more than 5 **Input Images** are
  connected. Before, it sent the first 5 and dropped the rest without a message. A saved workflow
  with 6 or more images now stops with an error: remove images until 5 remain.
  [#966](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/966)
- **Breaking:** `Search Replace Text` inserts `replacement_text` exactly as typed when `use_regex`
  is off, so Windows paths and other backslashes come through unchanged. A workflow that relied on
  `\n` becoming a newline in plain mode now gets a literal `\n`; turn on `use_regex` for escapes.
  With `use_regex` on, an invalid pattern or group reference fails the node with an error instead of
  returning the input unchanged.
  [#1072](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1072)
- Add Overlay keeps the base video's audio. The result was silent before, even when the base had
  sound.
  [#1063](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1063)
- Add To List no longer shows `skip_empty_values` as an output. The toggle stays on the node and
  can still be connected as an input. A saved workflow that connected from that output loses the
  connection when it loads.
  [#1077](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1077)
- Agent and Griptape Cloud Prompt load again on an engine that no longer offers `o3`, `o4-mini`,
  `gpt-5.2-chat` or `gemini-3.5-flash`.
- `Aspect Ratio` labels its `5:7`, `12:13`, `13:14`, `14:15` and `15:16` presets portrait, matching
  the shape they produce, and drops five presets that repeated another ratio (`10:16`, `12:16`,
  `16:12`, `18:9`, `9:18`). Saved workflows using an old name load with the preset of the same ratio.
  [#1048](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1048)
- `Audio Details` reads audio with the FFmpeg bundled with the library, so it works without FFmpeg
  installed. When the audio can't be read, the node fails with the reason instead of reporting 0
  and `UNKNOWN` as if the clip were empty.
  [#1058](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1058)
- `Change Speed` keeps the audio in sync with the picture when `speed` is above 2.0 or below 0.5.
  The audio was sped up 4x or slowed to 0.25x at every speed outside that range.
  [#1061](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1061)
- `Compare Numbers` defaults `evaluate` to `A == B`, so a new node compares A and B without opening
  the dropdown first.
  [#1038](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1038)
- Concatenate Videos saves the joined video instead of failing after ffmpeg finishes. It has an
  `output_file` setting (default `concatenated.mp4`) whose extension follows `output_format`.
  [#1059](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1059)
- `remove_blank` and `remove_duplicates` on Create List, Create Image List and the other typed
  create list nodes work on items that aren't text. `remove_blank` drops missing items and blank
  text, and `remove_duplicates` keeps the first copy of each item in its original order. Images
  count as duplicates when they share a URL.
  [#1032](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1032)
- Evaluate Text Result keeps `score` between 0 and 1 when the model scores outside 0 to 10, and the
  `Examples` tooltip describes the preset picker.
  [#1073](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1073)
- `Extract Audio` and `Extract Last Frame` fill `was_successful` and `result_details` after a run,
  and a failure such as a missing file or a video with no audio goes to a connected failure output
  instead of stopping the workflow.
  [#1068](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1068)
- `Extract Frames` and `Extract Last Frame` work with newer ffmpeg releases that dropped the
  `-vsync` option, and an `Extract Frames` failure shows ffmpeg's error instead of its version
  banner.
  [#1130](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1130)
- `Flux 3 Video Edit` and `Flux 3 Video Upscale` stop before the run when the input video's base64-encoded
  data URI is over the 50 MiB request limit (about 37.5 MiB of MP4), instead of sending it.
  https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1052
- Gemini Omni Flash Generation fails before submitting when a reference image or the deprecated
  `image` can't be loaded, instead of dropping it and sending a different, still-billed request.
  [#1036](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1036)
- `Get Index of Item` returns `-1` when `item` is not in the list instead of failing.
  `Remove From List` outputs the list unchanged when `item` is not in it, and reports that `index`
  or `item` must be set when the one in use is empty.
  [#1069](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1069)
- Image Bash raises an error naming the unknown `canvas_size` value, such as a stale saved one, and
  listing the valid ones, instead of failing with `KeyError: 'HD'`.
  [#1067](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1067)
- `Image Blend Compositor`'s `logical_and`, `logical_or` and `logical_xor` modes threshold both
  images to black and white at mid-gray and combine them, instead of failing or returning the blend
  image. `exclusion` is a true exclusion blend instead of failing.
  [#1060](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1060)
- `Image Blend Compositor` modes other than `normal` cover the whole base image when the blend
  image is centered. Before, the resized result was offset by the original blend image's centering,
  so part of the base showed through unblended and the rest was cropped.
  [#1060](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1060)
- `quality` sets the JPEG and WEBP compression in `Resize Image`, `Flip Image`, `Rotate Image`,
  `Adjust Image EQ`, `Adjust Image Levels`, `Bloom Effect`, `Gaussian Blur Image`,
  `Grayscale Image`, and `Add Bounding Boxes`. Its default of 95 now applies, so JPEG and WEBP
  outputs left at the default come out larger than before. `Crop Image` writes WEBP lossy at its
  `output_quality`; pick PNG for lossless output.
  [#1064](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1064)
- `Get Index of Item`, `Get List Contains Item` and `Replace In List` treat `0`, empty text and
  `False` as real values, so searching a list for `0` finds it and replacing with `0` works.
  [#1070](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1070)
- `List to Dict Keys` keeps values typed into `KeyValuePairs` when `keys` contains blanks or repeats
  and `optional_values` is partly filled. With `maintain_duplicates` off, a repeated key keeps its
  provided value instead of being reset to empty by a later occurrence.
  [#1046](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1046)
- `Load GLTF` accepts an empty `gltf` value, a path, or a GLTF artifact without raising an error.
  Setting `gltf` to a value without a snapshot clears `image`.
  [#1037](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1037)
- Math Expression evaluates `atan2`, `log10`, `log2`, and `pi` instead of returning `0`, including
  with implicit multiplication such as `2pi`, `a pi`, and `3log(a)`.
  [#1080](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1080)
- `MiniMax Hailuo Video Generation`: choosing a model now selects its default **resolution** when
  the current one isn't offered, so picking Hailuo 2.3 Fast no longer fails on the first run. A
  duration the model doesn't offer, such as 10 s on Hailuo 2.3 Fast, is no longer sent to MiniMax, and
  unsupported durations and resolutions are reported before the run starts.
  [#1042](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1042)
- Tooltips describe what the parameters do: `midtones` on Adjust Image Levels (values above 1.0
  lighten), `top_p` and `p` on the prompt model nodes, `input_image` and `channel` on Apply Mask,
  `output` on Describe Image, `agent`, `prompt`, `enhance_prompt` and `output` on Generate Image,
  `instruction` on Askulator, and `direction` on Flip Video, which also offers `both`.
  [#1078](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1078)
- Ollama Prompt keeps a real model name in `model` when the Ollama server isn't running, and the
  run stops with an error saying the server can't be reached. The model list no longer offers a
  "Refresh Models..." entry; use the refresh button next to `model`.
  [#1034](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1034)
- OmniHuman Video Generation leaves `prompt`, `seed`, and `fast_mode` out of the request on
  OmniHuman 1.0, where they are hidden, and no longer sends a seed of `-1` on OmniHuman 1.5.
  [#1050](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1050)
- OmniHuman Subject Detection reads the detection result whether or not the provider response is
  wrapped, no longer fails with a `TypeError` when the response carries no `resp_data`, and fails
  the node, naming the provider status, when detection did not finish or reported no status. A
  `provider_response` that can't be parsed fails the node with the parse error.
  [#1035](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1035)
- OpenAI Image Generation shows `style` for DALL-E 3, the only model that uses it, and hides it
  for GPT Image 1 and DALL-E 2.
  [#1075](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1075)
- `Qwen Image Edit` generates one edited image per run however many images are connected to
  `Images to Edit`, rather than one per input image when only one could be output and the rest
  were billed and discarded.
  [#1052](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1052)
- Random Number keeps results within a range whose maximum is 0, such as -10 to 0, instead of
  treating that maximum as 100. The `maximum` tooltip now says it is inclusive in both modes.
  [#1039](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1039)
- `Json Replace` and `Yaml Replace` write the value when the path ends in a list index, such as
  `items[0]`, and when a list index past the end is followed by a key, such as `items[2].title`.
  The list is padded with nulls up to the index.
  [#1033](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1033)
  [#1081](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1081)
- `Rescale Image` keeps every side at least 1 pixel in percentage, width, and height modes, so a
  small image or scale no longer fails with `height and width must be > 0`.
  [#1066](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1066)
- Resolve Macro Path and Resolve Macro Paths return URLs and filenames with braces unchanged, so a
  URL is no longer turned into a bogus local path and a filename like `notes {draft}.txt` no longer
  fails the run.
  [#1043](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1043)
- Add RGB Shift runs with the tear effect on and an output frame rate other than `auto`.
  [#1062](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1062)
- `Seedance Video Generation` sends resolution, ratio, duration, and camera-fixed only as request
  settings, so the prompt the model sees is the text you typed, without flags appended.
  [#1052](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1052)
- Sort List sorts text holding a malformed JSON list, such as `[3, 1, 2` or `[3,1,2,`, instead of
  returning an empty list.
  [#1045](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1045)
- `Scrape Web`, `Search Web`, `Date and Time`, `Summarize Text`, `Askulator`, `Evaluate Text Result`
  and `Random Text` (when it writes a sentence or paragraph) stop before the run when neither a
  Griptape Nodes license nor `GT_CLOUD_API_KEY` is set, instead of failing during the model call.
  [#1076](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1076)
- Temp Filename fails when `directory` doesn't exist or isn't a folder, or the name can't be
  generated, instead of putting the error text in `filename`. The `suffix` tooltip now says the
  suffix comes before the extension.
  [#1047](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1047)
- Trim Video and Split Video cut at the requested frame on 30 and 60 fps videos. They were treated
  as drop-frame NTSC, so timecode cuts landed up to two frames off. Frame-range cuts no longer drop
  or add a frame at either end, and a time whose seconds end in .9995 or more no longer cuts almost
  a second early.
  [#1028](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1028)
  [#1021](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1021)
- `Tripo Text to 3D` and `Tripo Image to 3D` show the missing-secret message when
  `api_key_provider` is switched to your own key and no Tripo key is set, as `Tripo Multiview to 3D`
  already did. The `pbr` tooltip on all three Tripo nodes no longer claims it forces `texture` on.
  [#1051](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1051)
- Veo 3 Video Generation refuses to run when `resolution` is 1080p or `reference images` are
  connected and `duration_seconds` is not 8, or when `reference images` are connected with Veo 3.1
  Fast. The 1080p case used to send the request anyway; the reference-image cases failed partway
  through the run instead of before it.
  [#1052](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1052)
- Crop Video, Add Overlay, Add Film Grain, Concatenate Videos, and Combine Masks Video size
  rotation-tagged vertical videos by their displayed frame, so crops, overlays, and joins on phone
  clips land where expected. Get Video Metadata reports the displayed width, height, and aspect ratio.
  [#1145](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1145)
- WAN Reference to Video Generation shows Reference Video 2 once Reference Video 1 is connected or set, and
  Reference Video 3 once Reference Video 2 is, so a second and third reference video can be used.
  [#1040](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1040)
- The Workflow Node now says why its workflow could not be loaded, such as the workflow nesting
  itself deeper than `max_workflow_recursion_depth`, instead of only "Failed to load subflow".
  [#5665](https://github.com/griptape-ai/griptape-nodes-engine/issues/5665)
- Write Image Metadata's unsupported-format error lists every supported format, WEBP included, and
  its description covers JPEG, TIFF, MPO and WEBP as well as PNG.
  [#1044](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1044)

## [0.92.0] - 2026-11-24

### Added

- Extract PDF Images shows the PDF itself, one page at a time, with arrows to step through the
  pages before you extract. The `rotation` setting turns the page as it will be extracted, and a
  password-protected PDF asks for `password` in the viewer.
  [#999](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/999)
- `OpenAI Image Generation` offers `GPT Image 2.6 Sunburst` and `GPT Image 2.6 Flare`, with a
  `complexity` setting and `gif` output whose `frame_count` and `frame_duration_ms` you can set.
  [#912](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/912)
- Load PDF shows the PDF itself, one page at a time, with arrows to step through the pages. A
  password-protected PDF asks for `password` in the viewer.
  [#1020](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1020)
- The library now carries its own node docs. Open the **Docs** panel in the editor to read a page
  for each node in the Standard Library, with notes on how its parameters behave. Engines older
  than 0.110.0 ignore the pages, so nothing changes for them.
- `Resize Image` and `Resize Video` have a `divisible by` resize mode that snaps the output width and
  height to multiples of a `divisor`, shown in the live preview, for models that only accept such
  sizes. Set `rounding`, `preserve_aspect_ratio`, and `anchor_dimension` to control how; `Resize
  Video` takes even divisors only.
  https://github.com/griptape-ai/griptape-nodes-library-standard/issues/987
- `Switch` sends the flow down one of many exits: add a case per row, and the first case that
  matches the value sets the exit, with `Default` when none match. `*` and `?` in a case are patterns
  (`*fx` matches `fx` and `cfx`), a bool adds `true` and `false` cases, and `Path` picks a field out
  of a dictionary, JSON or YAML value. Each case can have an optional input for data to pass on,
  and `Result` carries the matching case's data.
  [#1023](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1023)
- `Transcribe Audio` accepts a video on its `audio` input and transcribes the video's audio track,
  so an `Extract Audio` node is no longer needed in between.
  https://github.com/griptape-ai/griptape-nodes-library-standard/issues/981
- `Trim Audio` trims audio to a start and end time. Its waveform player has draggable in and out
  markers that set `start_time` and `end_time`, a strip along the bottom that shifts the whole range,
  and plays while you scrub. Mark In and Mark Out buttons (also the I and O keys) set a point at the
  current time. You can also type the times or wire them in. An `end_time` of 0 keeps everything after
  the start. For clips over 30 minutes the waveform is not drawn, and a badge on the player says so.
  https://github.com/griptape-ai/griptape-nodes-library-standard/issues/643

### Changed

- The first `Agent` or tool node added to a workflow now appears right away instead of pausing for
  a second or more, and up to half a minute right after a library update. The Anthropic, Cohere,
  Bedrock, web search, web scraping, and calculator packages now load only when a node uses them.

## [0.91.1] - 2026-11-18

### Added

- `Add Overlay` has `choke` and `edge_softness` settings that trim a halo off a soft-edged overlay.
  `choke` shrinks the overlay's alpha inward by that many pixels, which drops edge pixels still
  carrying the footage's original background color. `edge_softness` blurs the choked edge so it does
  not look hard. Both default to 0, which leaves the overlay unchanged.
  [#985](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/985)
- `Add Overlay` has an optional `matte_video` input. Its brightness (white is visible, black is
  transparent) replaces the overlay's alpha, so an overlay can be paired with a separate mask video
  or image. It also has an `alpha_convention` option, `straight` (default) or `premultiplied`, for
  overlays whose own alpha is premultiplied, which removes the dark fringe on their soft edges.
  [#985](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/985)
- `Add Overlay` accepts a still image as the base `video` input, so a video overlay can be
  composited onto a picture. The result takes the overlay video's length and frame rate. An image
  overlay on a video base already worked and still runs for the length of the video. Connecting
  two images is an error, because the result would have no length.
  [#985](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/985)
- `Directory Output Settings` configures the folder a node's **Directory** parameter writes
  into, using situation templates and macro expansion — the folder counterpart to
  `File Output Settings`.
  [#945](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/945)
- `Kling Omni Video Generation` takes middle frames on Kling 4.0: keyframes between the first and
  end frame, in playback order, referenced in the prompt as `@middle_frame_1`, `@middle_frame_2`
  and so on. They count toward Kling's 10-image limit.
  [#993](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/993)
- `Kling Omni Video Generation` takes up to 5 reference videos on Kling 4.0 and Kling 4.0 Flash.
  `reference_video` stays as the first video, and the new `additional reference videos` list holds up
  to 4 more. The extra videos are feature references, referenced in the prompt as `@video_2` to
  `@video_5`.
  [#993](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/993)
- `Seedance 2.5 Video Generation` can render 4k video, in Normal mode and for a Final made from a
  Draft. 4k jobs can queue for a while, and 4k output is 10-bit H.265/HEVC.
  [#1001](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1001)
- `Seedance 2.5 Video Generation` can generate a 480p Draft and use its Draft Task ID to create a
  1080p Final video. The two steps are billed separately, and Draft Task IDs expire after 14 days.
  [#943](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/943)

### Changed

- **Breaking:** `Extract Frames` and `Extract PDF Images`'s **Directory** is now a folder name
  placed by the project's `save_output_directory` situation, or an absolute path used as given.
  Saved workflows using the old default are updated automatically; any other `{...}` template
  value must be re-entered as a folder name. On `Extract Frames`, **Directory** now sits above
  **Output Settings** instead of inside it.
  [#945](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/945)
- **Breaking:** `Extract Frames` and `Extract PDF Images` now fail when a `File Output Settings`
  node is wired to **Directory** instead of a `Directory Output Settings` node, since it names a
  file, not a folder. Disconnect it and use the gear button to connect a
  `Directory Output Settings` node.
  [#945](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/945)
- `Add Overlay` `amount` now defaults to 1.0 instead of 0.5, so a new node shows the overlay at full
  strength. A node that already has an `amount` value saved in a workflow keeps it.
  [#985](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/985)
- Image Details `image` can now also be used as an output, so the analyzed image can be wired on to
  the next node directly.
  [#990](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/990)
- `Kling Omni Video Generation` shows `element_ids` and `voice_ids`, and the Advanced References
  group that holds them, only when `API Key Provider` is set to Customer. Element and voice IDs belong
  to the Kling account that created them, so they don't resolve on Griptape's key. An input that already
  holds a value stays visible so it can be cleared.

### Fixed

- **Breaking:** `Add Overlay` blend modes other than `overlay` now respect the overlay's
  transparency. Before, transparent pixels were blended as black, which produced dark fringes and
  boxes around PNG and alpha-video overlays. A saved workflow that uses a transparent overlay with
  one of those modes now renders the base video through the transparent areas. Overlays without
  transparency look the same as before.
  [#985](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/985)
- A save node with `File Output Settings` connected writes into the folders its **filename** names.
  `renders/bars.png` now saves under `renders/` (and the file type's folder, such as `images/`);
  before, the run dropped both and saved straight into `outputs`.
- `Kling Image to Video Generation` and `Kling Omni Video Generation` no longer drop Kling 4.0-only
  inputs without saying so after switching back to an earlier model. Populated `middle_frames`,
  `voice_ids` and an `audio` of `original` stay visible, and the run is blocked with a message
  saying to clear them or select Kling 4.0.
- `World Labs World Generation` accepts an image or video picked directly on its input. Before, the
  run failed with "Failed to get media bytes" unless the media came from a node such as `Load Image`.

## [0.91.0] - 2026-11-11

### Added

- `Agent`, `Griptape Cloud Prompt`, and `Describe Image` offer Claude Haiku 5.5 through
  Griptape Cloud.
- Extract PDF Images node pulls the images out of a PDF, such as the pages of a scanned document,
  at the resolution they are stored at. It saves them into a versioned folder like
  `extracted_v001/page_001.png`, lets you pick `png`, `jpg`, `webp`, or the stored format, and its
  `rotation` parameter turns every image by 90° or 180° with a live preview for scans stored sideways.
  [#934](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/934)
- Output format dropdowns on the image, video, audio, and 3D generation and processing nodes now carry
  the engine's `FileFormat` trait, so a host running the workflow (such as Nuke) can hide formats it
  cannot open. Needs engine 0.107.0 or later.
  [griptape-nodes-engine#6193](https://github.com/griptape-ai/griptape-nodes-engine/issues/6193)
- Flatten List node turns a list of nested lists into one flat list, keeping item order. `depth`
  limits how many levels it flattens; 0 flattens every level.
  [#936](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/936)
- FLUX 3 Image Generation, FLUX 3 Video Generation, FLUX 3 Video Edit, and FLUX 3 Video Upscale
  nodes run Black Forest Labs' FLUX 3 models (`flux-3-image`, `flux-3-image-klein`,
  `flux-3-video`, `flux-video-edit-v1`, and `flux-video-upscale-v1`).
  [#897](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/897)
- Added interactive previews for some image and video nodes.
- Ask Yes/No, Pick One, and Rate accept an optional Images input, so questions can classify or
  compare images. Context is optional when images are connected.
  [#778](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/778)
- `Kling Text to Video Generation`, `Kling Image to Video Generation` and `Kling Omni Video
  Generation` offer Kling 4.0 and Kling 4.0 Flash: 3-30s (Flash 3-20s) at 720p or 1080p (Flash
  720p), with a 21:9 aspect ratio. Image to Video takes middle keyframes with Kling 4.0, and Omni
  takes voice IDs and an `audio` setting that keeps the reference video's sound.
  https://github.com/griptape-ai/griptape-nodes-library-standard/issues/849
- Rotate Image node turns an image by 90°, 180°, or a custom angle.
  [#906](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/906)
- Eleven Labs Sound Effect Generation has a model dropdown offering Eleven Text to Sound v3
  alongside v2, which stays the default.
  [#894](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/894)

### Changed

- **Breaking:** `Extract Frames` now fails when the `File Output Settings` node wired to
  **Directory** has no filename set. Before, it ignored that node and saved to the **Directory**
  value. Set a filename on the `File Output Settings` node, or disconnect it to use **Directory**.
  [griptape-nodes-engine#5971](https://github.com/griptape-ai/griptape-nodes-engine/issues/5971)
- `Adjust Mask Size`'s adjustment is now a parameter you can set on the node or connect a value to.
- `Combine Masks` shows only the connections for its incoming masks, not each mask's image, since the
  interactive preview shows the combined result.
- `Image Grid Splitter`'s `preview` output no longer shows its image on the node, since the interactive
  preview shows the grid. It still outputs the image.
- Image nodes with a preview no longer update their output until you run them.
- List inputs that take images, videos, or audio, such as `input_images` on Google Image
  Generation and `additional_images` on Grok Image Edit, convert a file path to media in its own
  row, without rewriting the rest of the list. The library requires engine 0.105.0.
- Searching the node picker for "reformat", Nuke's name for resizing, finds Resize Image and
  Resize Video.
  [#902](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/902)
- `Crop Image` and `Crop Video`'s crop editors and their settings now stay in sync while you drag either one.

### Fixed

- Extract Frames saves into your home folder when `directory` starts with `~/`. It used to create a
  folder named `~` inside the project outputs folder.
  [#933](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/933)
- `Extract Frames` running in a worker now saves into the folder from a `File Output Settings`
  node wired to **Directory**, instead of the **Directory** value.
  [griptape-nodes-engine#5971](https://github.com/griptape-ai/griptape-nodes-engine/issues/5971)
- LTX Video to Video HDR's `project_path` shows placeholder text before a run saying the saved EXR
  ZIP's path appears there, and its tooltip points to `output_file` for where the ZIP is saved.
  [#946](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/946)
- `Set Color to Transparent`'s `grow_shrink` tooltip now says positive values grow the transparent area
  and negative values shrink it, which is what the setting has always done.
- `Workflow Node` inside an Isolated Execution group now reuses the workflow it imported on
  earlier runs instead of importing another copy on every run, and runs instead of failing to read
  the workflow's inputs and outputs. Requires engine 0.106.0.
  [#883](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/883)

## [0.90.3] - 2026-11-09

### Added

- `LTX Video Reframe` reframes a video to a new resolution or aspect ratio (1:1, 4:5, 5:4, 9:16 or
  16:9), with the model generating the extra area to match the original. Choose where the video sits
  with `placement_mode`: `center`, `anchor` (an edge or corner) or `rectangle` (exact `x`, `y`,
  `width` and `height`). Input videos can be up to 60 seconds and 1,800 frames.
  [#916](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/916)

## [0.90.2] - 2026-11-09

### Added

- The limits on unpacking an EXR ZIP (frames per archive, total unpacked size and size of one
  frame) are now library settings under `exr_sequence`, with the previous values as the defaults,
  so they can be raised without a code change.
  [#915](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/915)
- New `LTX Video Alpha Generation` node creates a greyscale alpha matte for a video, where white is foreground, black is transparent and greys are partly transparent. Turn on `output RGBA ProRes` to also save the input as a ProRes 4444 `.mov` with the matte as its alpha channel. These files are very large, so the option is off by default. The node also checks the video against LTX's limits before submitting, and waits longer for large linked videos.
  [#915](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/915)
- `LTX Video to Video HDR` gains an `LTX HDR (ACES)` model, now the default for new nodes, with an
  `output colour space` choice (ACEScg, ACEScct, linear sRGB or ACES2065-1) shown only for it. The node
  also outputs a `preview_video` (10-bit HLG MP4), an `EXR Sequence` and its `Colour Space` alongside
  the EXR ZIP. `LTX 2.3 Pro` is deprecated but still works in saved workflows. The node has a
  `Direct Download` option for outputs too large to host, and stops a run before submitting when the
  estimated output is over 4 GiB (about 4.3 GB) and that option is off.
  [#915](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/915)
- The `LTX Video Upscale` node upscales a video to 1080p, 4K or 8K with LTX AI through Griptape
  Cloud. Pick the size in `resolution`. Before it runs, the node checks the input's codec, size,
  frame count and frame rate, and names the limit a video breaks. Its advanced `Direct Download`
  option fetches the output straight from LTX instead of having Griptape Cloud host it.
  [#917](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/917)
- Nodes that support it gain an advanced `Direct Download` option. When on, outputs are downloaded
  straight from the provider to this machine instead of being hosted by Griptape Cloud, which suits
  very large outputs; Griptape Cloud does not keep them. These nodes also stop a run before
  submitting when the estimated output is over about 4.3 GB and the option is off,
  and fetch an output straight from the provider if Griptape Cloud could not host it.
  [#915](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/915)

### Changed

- LTX Video to Video HDR uploads the input video and sends LTX a public URL, falling back to a
  size-checked base64 data URI, and its input frame limits now match the LTX docs (273, 193 and 65
  frames at up to 1080p, 1440p and 2160p).
  [#915](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/915)

## [0.90.1] - 2026-10-29

### Fixed

- **Breaking:** Display Mask, Display Channel, Apply Mask, and Load Image return a fully opaque
  (all-white) mask when `channel` is `alpha` and the image is RGB, instead of the red channel. A
  saved workflow that relied on the red-channel mask should set `channel` to `red`.
  [#887](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/887)
- **Breaking:** Apply Mask outputs straight alpha: it keeps the input colors and only sets the
  mask as alpha, so soft edges no longer go dark in Merge Images. Workflows that worked around the
  old premultiplied output (Unpremultiply after Apply Mask, or Merge Images with `input_alpha` set
  to `premultiplied`) give a different result now; remove the workaround. Nodes that drop alpha
  without compositing, such as Bloom Effect and Color Match, now show the original colors where
  the mask was black instead of black. Save Image to `.jpg` composites over black, so it keeps the
  old look.
  [#888](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/888)

[Unreleased]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.95.0...HEAD
[0.95.0]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.94.0...v0.95.0
[0.94.0]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.93.0...v0.94.0
[0.93.0]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.92.1...v0.93.0
[0.92.1]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.92.0...v0.92.1
[0.92.0]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.91.1...v0.92.0
[0.91.1]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.91.0...v0.91.1
[0.91.0]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.90.3...v0.91.0
[0.90.3]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.90.2...v0.90.3
[0.90.2]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.90.1...v0.90.2
[0.90.1]: https://github.com/griptape-ai/griptape-nodes-library-standard/compare/v0.90.0...v0.90.1
