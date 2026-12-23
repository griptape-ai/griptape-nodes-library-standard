---
description: Converts a standard-range video to HDR, or raises it from 8-bit to 10-bit or 12-bit, with Topaz Hyperion 3.
when_to_use: Use it when you need an HDR version of an SDR clip, or smoother gradients and more room to grade in an 8-bit or AI-generated one.
---

## When to use it

You have an SDR clip and want either of these:

- **An HDR version for HDR screens.** Hyperion 3 HDR makes highlights brighter and colors wider.
- **More precision with the same look.** Hyperion 3 Bit-Depth keeps the original brightness and color space, removes banding, and leaves more room for grading and compositing.

Neither model changes the size or frame rate. To enlarge a clip, use [Topaz Video Upscale](TopazVideoUpscale.md) first.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own Topaz Labs key (`TOPAZ_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 600 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- The video is uploaded to Griptape Cloud storage as a short-lived public link, which is deleted after the run.
- The source must be mp4, mov or mkv. Other types such as webm or avi are rejected. A file with no extension is treated as mp4.

## Parameters

### model

| Model | Result | Extra controls |
|-------|--------|----------------|
| Topaz Hyperion 3 HDR (default) | HDR: PQ, BT.2020 | None, it is automatic |
| Topaz Hyperion 3 Bit-Depth | SDR: BT.709, at a higher bit depth | The five below |

### output_format

| Format | Bit depth | File |
|--------|-----------|------|
| H.265 (default) | 10-bit | mp4 |
| ProRes 422 HQ | 10-bit | mov |
| ProRes 4444 XQ | 12-bit | mov |

ProRes files are many times larger than H.265, and most browsers can't preview them.

### quant_strength / noise_strength / compression_strength

Hyperion 3 Bit-Depth only, from 0.0 to 1.0. How much banding (default 0.5), noise and grain (default 0.0) and compression artifacts (default 0.5) to remove.

### max_value_increase / min_value_decrease

Hyperion 3 Bit-Depth only, from 0.0 to 1.0, 0.0 by default. How far to extend the brightest and darkest values beyond the SDR range.

### video_output

The converted video, saved to the project under `output_file`. The default file name changes between .mp4 and .mov with `output_format`. A name you typed does not, so give it the matching extension.

## Edge cases

- An HDR result can look dark or flat in a preview or on a screen that only shows SDR. Check it on an HDR display.
- Interlaced footage converts poorly to HDR. Deinterlace it first.
- The HDR file carries no HDR10 mastering metadata (MaxCLL, MaxFALL). Add it later if your delivery needs it.
