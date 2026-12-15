---
description: Generates a greyscale alpha matte for a video with LTX, with an optional ProRes 4444 copy that carries the matte as its alpha channel.
when_to_use: Use it when you need to cut the subject out of a video without a green screen, as a matte or as a transparent clip.
---

## When to use it

You want a moving matte for a clip without a green screen. Connect the video to `video` and run the node. `mask_video` is a greyscale video where white is the subject, black is transparent and grey is partly transparent. Turn on `output_rgba_prores` to also get the original footage with that matte as its alpha. Without masks, LTX mattes the main subject of the shot. To choose a different subject, connect rough masks to `subject masks`.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own LTX Studio key (`LTX_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 600 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- Input limits: at least 1 fps, a long side of up to 3840 pixels, a short side of 480 to 2160 pixels, an aspect ratio no wider than 32:9, and 200 MB. The frame limit depends on the short side: up to 1080 pixels 3,072 frames, up to 1440 pixels 2,800 frames, and above that 720 frames.
- Billing is per second of video, by its short side. Hover over `video` in the editor to see the rates.
- A local file is uploaded to Griptape Cloud as a short-lived public link, which is deleted after the run. A public link to another website is sent as it is, and Griptape Cloud downloads it first, which can take about 2.5 minutes for a large file. A local file starts faster. If the upload is not possible, the video is embedded in the request instead, which only works for files up to about 11 MB.

## Parameters

### subject masks and mask times

Optional rough masks that choose which subject to matte. They are two lists paired by row: the first mask goes with the first time, and so on. Use up to five masks, each on a different frame.

- Paint what to keep white and what to exclude black, on a still from the video, keeping its framing and aspect ratio (within 1%). A rough shape is usually enough. Follow the subject's edges more closely when nearby objects look similar.
- Add a row to `mask times` with the time of the frame the mask was drawn on, in seconds from the start of the video. Use the frame's actual start time, from your editor's timecode or from ffprobe's `pts_time`, measured from the start of the clip. A clip does not always start at 0: if ffprobe reports `pts_time=5.0` for the first frame, that frame's mask time is `0.0`, so subtract the clip's start offset (`ffprobe -show_entries format=start_time`). Its frame number divided by the frame rate is only right for a constant frame rate: on a variable-frame-rate clip it can be wrong by a fraction of a second. The node only checks that no two masks share a time, because LTX keeps the clip's own timing and decides which frame each time falls on. With a single mask and no time, the mask is at 0 seconds.
- Start with one mask where the subject is clearly visible. Add more after an occlusion, a cut, when the subject re-enters or turns, or when a new object enters that you want to exclude. Select the same subject in every mask.
- The node sends every mask as an 8-bit greyscale PNG, because LTX refuses masks with an alpha channel. Transparent areas count as black, so a white shape painted on a transparent layer works. A 16-bit greyscale PNG is scaled to 8 bits. A 16-bit RGB PNG that uses a transparent colour is refused: save it as 8-bit, as greyscale, or with an alpha channel. Colour profiles are not kept.

### output_rgba_prores

Also saves the input as a ProRes 4444 `.mov` with the matte as straight alpha. Its colour keeps the input's bit depth, up to 10 bits, and its colour tags, so an HDR input stays HDR. Its alpha is the matte at 10 bits, finer than the 8-bit matte MP4. The files are very large, about 42 MB per second at 1080p and 172 MB per second at 4K. `rgba_video` and `rgba_video_file` only show when this is on. When it is off, the matte is fetched straight from LTX.

### direct_download

Downloads the results straight from LTX to this machine instead of through Griptape Cloud hosting. Always on when `output_rgba_prores` is off. Griptape Cloud keeps no copy in this mode, so **Refresh** fails once LTX has removed the files.

### mask_video

The 8-bit matte as an MP4, saved at `output_file`. Both outputs have the input's frames and frame timing, so a 23.976 fps clip stays at 23.976 fps.

### rgba_video

The ProRes 4444 `.mov`, saved at `rgba_video_file`. Empty unless `output_rgba_prores` is on.
