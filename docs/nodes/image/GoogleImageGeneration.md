---
description: Generates or edits images with Google Gemini image models (Nano Banana 3, Nano Banana Pro, Nano Banana 2.1 and Nano Banana 2), with optional reference images and search grounding. Nano Banana 3 can also split an image into layers or segment its objects.
when_to_use: Use it when you want Gemini image results, including edits and compositions guided by up to 14 reference images, or to split an image into layers or separate objects.
---

## When to use it

Write a prompt to generate an image. Add reference images to edit one or to combine several. With Nano Banana 3, set `task` to split an image into layers or to return each of its objects as a separate image.

Four models are offered:

- `gemini-3-pro-image` (Nano Banana Pro) is the default.
- `gemini-nano-banana-3` (Nano Banana 3) adds wider formats, sizes up to 8K, `task`, `transparent_background` and `thinking_level`.
- `gemini-nano-banana-2.1` (Nano Banana 2.1) and `gemini-3.1-flash-image` (Nano Banana 2) add wider formats and image search. Nano Banana 2 also adds a `512` size.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own Google Cloud service account JSON (`GOOGLE_SERVICE_ACCOUNT_JSON`) instead, set **Credentials Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 600 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.

## Parameters

### prompt

What to generate. Required for `Generate`. For `Decompose into Layers` and `Segment Objects` it is optional and adds to the task's instructions, for example to say which objects to pick out.

### task

Nano Banana 3 only. It is hidden on the other models, which always generate.

- `Generate`, the default, generates or edits an image from the prompt.
- `Decompose into Layers` splits each input image into layers, ordered back to front.
- `Segment Objects` returns each object in each input image as its own image.

`Decompose into Layers` and `Segment Objects` need at least one image in `input_images`, or the run fails before it starts. Their results come back on a transparent background, in `all_images`, keeping the input image's aspect ratio. The model names each layer or object, in the same order, in `result_details` and the hidden `text` output.

### input_images

Up to 14 reference images. Optional for `Generate`, required for `Decompose into Layers` and `Segment Objects`.

### aspect_ratio

The choices depend on the model. Nano Banana 3, Nano Banana 2.1 and Nano Banana 2 add `1:4`, `1:8`, `4:1` and `8:1`. `Decompose into Layers` and `Segment Objects` ignore it and keep the input image's aspect ratio.

### image_size

`1K`, `2K` or `4K`. Nano Banana 3 also offers `8K`, and Nano Banana 2 offers `512`.

### transparent_background

Nano Banana 3 only. Generates images with a transparent background. `Decompose into Layers` and `Segment Objects` always do.

### auto_image_resize

On by default. Reference images over 7 MB are shrunk to fit. Turn it off to fail instead.

### temperature and top_p

Control how random the output is. Lower values give more predictable results. The defaults are 1.0 and 0.95.

### thinking_level

Nano Banana 3 only. How much the model reasons before generating: `minimal`, `medium` (the default) or `high`. Higher levels take longer.

### use_google_search

Lets the model ground its response with Google Search.

### use_google_image_search

Nano Banana 2.1 and Nano Banana 2 only. Lets the model ground its response with Google Image Search. It can be combined with `use_google_search`.

### image

The first generated image.

### all_images

Every generated image as a list. It is hidden by default and appears once `Decompose into Layers` or `Segment Objects` is selected.

### text

Any text the model returned alongside the images, such as layer or object names. It is hidden by default. It is also added to `result_details`.
