---
description: Generates a video with sound from a prompt, first and last frames, or reference images, videos and audio, with the MiniMax H3 models.
when_to_use: Use it when you want a 4 to 15 second clip with sound from MiniMax H3, up to 2K, or want to guide a clip with several references.
---

## When to use it

You want a clip of 4 to 15 seconds from a prompt, from a still image, or guided by reference images, videos and audio. Pick the work with `mode`. For the older Hailuo 2.3 and Hailuo 02 models, use [MiniMax Hailuo Video Generation](MinimaxHailuoVideoGeneration.md).

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own MiniMax key (`MINIMAX_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 1800 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- MiniMax reads images, videos and audio from links. Local files are uploaded to Griptape Cloud storage as short-lived public links, which are deleted after the run. Media that already has a public URL is not uploaded.

MiniMax rejects media outside these limits. The node checks the counts, but not each file.

| Media | Count | Limits for each file |
|-------|-------|----------------------|
| Images | 9 references, or 1 first and 1 last frame | JPG, PNG, WebP, HEIC or GIF, up to 30 MB, 256 to 5760 px a side, aspect ratio between 2:5 and 5:2 |
| Videos | 3 | MP4 or MOV (H.264 or H.265), up to 50 MB, 2 to 15 seconds, 15 seconds in total |
| Audio | 3 | WAV or MP3, up to 15 MB, 2 to 15 seconds, 15 seconds in total |

A run takes at most 12 references in total.

## Cost

A run is billed for each second of video it makes, at a rate set by the model and resolution. Reference videos add their own length at the same rate. The first five images are free and each one after that is billed. Reference audio is free.

## Parameters

### model

| Model | Resolutions | Good for |
|-------|-------------|----------|
| MiniMax H3 | 768P, 2K | The highest quality |
| MiniMax H3 Highspeed | 480P, 768P | A balance of quality and speed |
| MiniMax H3 Lite | 480P, 768P | The lowest cost |

### mode

- **Text to Video** uses only the prompt.
- **First/Last Frame** starts the video on `first_frame`, ends it on `last_frame`, or both. Connect at least one.
- **References** guides the video with `reference_images`, `reference_videos` and `reference_audio`. Connect at least one.

Inputs for the other modes are hidden. If one is still connected, it is ignored.

### prompt

Required in every mode, up to 7,000 characters.

### ratio

The shape of the video. In **References** mode, MiniMax H3 and Highspeed also offer `adaptive`, which picks a shape from the references. In **First/Last Frame** mode the video follows the image, so `ratio` is hidden.

### duration

4 to 15 seconds.

### generate_audio

On by default. Turn it off for a silent video.
