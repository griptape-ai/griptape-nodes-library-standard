---
description: Renders a 3D layout, such as a clay render or viewport playblast, in the look of a reference image with LTX, keeping the layout's camera, motion and framing.
when_to_use: Use it to turn a previs or blocking pass from a 3D tool into a finished-looking shot, styled by a single look image.
---

## When to use it

You have a layout from a 3D tool, such as a clay render, a grey-shaded animatic or a viewport playblast, with the camera move, composition and timing you want. Give the node that layout, a look image showing the lighting, materials and style you want, and a prompt describing the action. LTX renders the shot in that look, following the layout's camera path and spatial structure.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own LTX Studio key (`LTX_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 1200 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- The node checks the layout and every image against LTX's limits before uploading anything, and stops with a message saying what to change. The layout must be a constant 20 to 60 fps, up to 385 frames (about 16 seconds at 24 fps), with a long side up to 1920 px and a short side of at least 512 px, as H.264 or H.265 in MP4, MOV or MKV, up to 200 MB. Limits on something the node can only estimate, such as a frame count worked out from the clip's length, show a warning and the run carries on, so LTX decides.
- Local files are uploaded to Griptape Cloud as short-lived public links and deleted after the run. A public link to another website is sent as it is. If an upload is not possible, the file is embedded in the request instead, which only works for small files.
- Billing is per second of output video, which is the same length as the layout.

## Parameters

### input video

The layout. The render has the same frame count, frame rate and frame size, and its audio if it has any. Clips over 241 frames are rendered by LTX in overlapping segments.

### look image

The look reference: an image showing the lighting, materials and visual style you want for the whole shot, as PNG, JPEG or WebP up to 15 MB. LTX centre-crops and scales it to the video's size, so give it roughly the layout's shape to keep important details inside the crop.

### prompt

The intended render, including the action and any important visual details, up to 5,000 characters. For example, `A bicycle rolls down a cobblestone street in warm evening light.`

### keyframe images, keyframe times and keyframe strengths

Optional stills that show the desired render at specific moments, for more control than the look image alone. They are lists paired by row: the first image goes with the first time and the first strength, and so on. Use up to three keyframes.

- Add a row to `keyframe images` for each still, and a row to `keyframe times` with its time in seconds from the start of the layout.
- With a single image and no time, the keyframe is at 0 seconds, the first frame.
- Times run from 0 to 19.25 seconds and are rounded to the nearest frame. A time past the end of the clip counts as the last frame. Two keyframes can't land on the same frame.
- `keyframe strengths` sets how strongly each still guides its frame, from 0 to 1. Leave a row, or the whole list, empty for LTX's default of 1. A row can be wired to a list, which fills that row and the rows after it in place; an unset row keeps its position.
- Each of the three lists is either connected as a whole or filled in row by row, not both. A connected list with rows set by hand is refused, because the rows can't be paired reliably with the connected items. In a list filled in row by row, a row can be wired to a list: its items fill that row and the next ones in place, and an unset row keeps its position.
- Each still must have the same framing and aspect ratio as the layout, within 1%, and be PNG, JPEG or WebP.

### video_url

The rendered video, saved at `output_file`.

## Tips

- Export the layout with the final camera move and timing. The render follows them closely.
- Keyframes guide single frames; the look image guides the whole shot. Add a keyframe where the look must be exact, such as a hero moment or a new area revealed by the camera.
- If a layout you trimmed without re-encoding it (for example with `ffmpeg -c copy`) is refused for having too many frames, even though it is shorter than 385 frames, re-encode it and try again, for example `ffmpeg -i in.mp4 -c:v libx264 -crf 18 out.mp4`. The container of a trimmed copy can report a different frame count from the frames it holds, and the check by Griptape Cloud follows the container.
