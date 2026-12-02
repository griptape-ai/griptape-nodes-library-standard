---
description: Blends an element you have placed over a background shot into that shot with LTX, matching its lighting and colour and adding details such as contact shadows.
when_to_use: Use it when you have a rough comp of an element over a plate and want it to sit in the shot without finishing the comp by hand.
---

## When to use it

You have placed an element over a background plate, such as a prop, a person or a 3D render, and the result looks pasted on. Export that rough comp as one video and connect it to `input video`. LTX returns the same shot with the element blended in. It matches the lighting and colour, softens hard edges and adds details such as contact shadows and reflections.

The node does not place the element for you. Set its scale, position and timing in your editor first, and track it if the camera moves. Rough edges and mismatched lighting are fine. To lift an element off its original background, run that footage through **LTX Video Alpha Generation** and use the cutout in your comp.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own LTX Studio key (`LTX_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 1200 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- The node checks the video against LTX's compositing limits before uploading anything, and stops with a message saying what to change. The limits cover frame rate, length, frame size, codec and file size. Re-encode to H.264 MP4 if it says the format or frame rate is not supported. Limits on something the node can only estimate, such as a length read from a tag or a frame count worked out from the length, show a warning and the run carries on, so LTX decides. If the video looks like it has a variable frame rate, the node does the same. Re-encode it at a constant frame rate if LTX rejects it or the result looks off.
- A local file is uploaded to Griptape Cloud as a short-lived public link, which is deleted after the run. A public link to another website is sent as it is. If the upload is not possible, the video is embedded in the request instead, which only works for files up to about 11 MB.
- Billing is per second of input video, by its short side.

## Parameters

### input video

The rough comp: the background plate with your element already placed over it, as one video. The result keeps its frame rate, frame count and orientation, and its audio if it has any.

### prompt

Optional. Describe the element you added and where it sits, such as `The red bag on the left.` This helps when the element could be mistaken for part of the plate. Leave it blank to send no prompt.

### video_url

The composited video, saved at `output_file`.

## Tips

- Review fast movement and complex occlusions in the result closely. Those moments are the most likely to show artefacts.
- Keep test clips short while you dial in the comp. Billing is per second of input, and the frame limit drops as the frame size grows, to about 7.7 seconds for a 4K clip at 24 fps.
