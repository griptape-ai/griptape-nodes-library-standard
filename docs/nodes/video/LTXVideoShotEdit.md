---
description: Carries edits you make to one to three still frames of a clip across the whole shot with LTX, following the clip's motion, framing and camera movement.
when_to_use: Use it when you want to change something in a shot, such as an object, clothing, lighting or the overall look, by editing a single frame instead of every frame.
---

## When to use it

You want to change something in a shot without painting every frame. Examples are recolouring a jacket, removing or swapping an object, relighting the scene or restyling the whole shot. Export a frame from the clip and make the change in an image editor. Then give the node the clip, the edited still with its time, and a short instruction. LTX applies the change across the shot, following the source clip's motion and camera.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own LTX Studio key (`LTX_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 1200 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- The node checks the clip and every still against LTX's limits before uploading anything, and stops with a message saying what to change. The limits cover frame rate, length, frame size, codec and file size, plus each still's format, size and aspect ratio. Shot Edit takes short clips, about 10 seconds at 24 fps and up to 1920×1080. Limits on something the node can only estimate, such as a frame count worked out from the clip's length, show a warning and the run carries on, so LTX decides. A clip that looks like it has a variable frame rate does the same. Re-encode it at a constant frame rate if LTX rejects it or the result looks off.
- Local files, both the clip and the stills, are uploaded to Griptape Cloud as short-lived public links and deleted after the run. A public link to another website is sent as it is. If an upload is not possible, the file is embedded in the request instead, which only works for small files.
- Billing is per second of input video, by its short side.

## Parameters

### input video

The source clip. The result has the same frame count, frame rate and frame size, and its audio if it has any.

### keyframe images and keyframe times

The edited stills and where they fall in the clip. They are two lists paired by row: the first image goes with the first time, the second with the second, and so on. Use up to three keyframes.

- Add a row to `keyframe images` for each edited still, and a row to `keyframe times` with its time in seconds from the start of the clip.
- With a single image and no time (the list empty, or its one row left blank), the keyframe is at 0 seconds, the first frame.
- Times run from 0 to 12.05 seconds and are rounded to the nearest frame. A time past the end of the clip, up to 12.05 seconds, counts as the last frame. Two keyframes can't land on the same frame. If the clip's frame timing is uneven, so the node can't tell which frame a time falls on, it shows a warning instead of stopping.
- Each still must have the same aspect ratio as the clip, within 1%, and be PNG, JPEG or WebP. Edit the original frame at full resolution and keep its framing.

### prompt

One short instruction describing the change shown in the stills, starting with a verb such as *add*, *remove*, *replace* or *relight*. For example, `Change the jacket from blue to red.` Name the exact target if the shot has similar objects.

### effect_strength

How strongly the edit is applied. The default is `1.0`. Lower it if the edit overpowers the shot.

### video_url

The edited video, saved at `output_file`.

## Tips

- Start with one edited frame at 0 seconds. That is usually enough for a change that applies to the whole shot, such as a restyle.
- Add keyframes when the edit has to change during the clip. Examples are an edit that starts partway through, a cut to a new angle, different edits for different subjects, or a target that turns to a new side.
- Leave everything outside the edit exactly as it is in the source frame. Other changes in the still can carry through to the result.
- If you show the same edit in several keyframes, keep it consistent across them.
