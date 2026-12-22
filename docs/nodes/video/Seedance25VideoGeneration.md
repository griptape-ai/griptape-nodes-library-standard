---
description: Generates, edits or extends a video with Seedance 2.5 or 2.6, using text, frames, or reference images, videos and audio.
when_to_use: Use it when you want to edit or extend an existing clip, work with many references, render a cheap Draft before a 1080p or 4k Final, or generate clips up to 30 seconds.
---

## When to use it

You want one node for Seedance 2.5 and 2.6: text-to-video, first and last frames, references, editing and extending a video. Pick the work with `task`.

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). To use your own BytePlus ModelArk key (`SEED_API_KEY`) instead, set **API Key Provider** to **Customer**.
- The node waits for the result. `timeout` sets how long, 600 seconds by default, or 0 for no limit. If a run times out, the **Refresh** button on the node fetches the result later.
- Seedance does not accept video as base64. Local reference videos are uploaded to Griptape Cloud storage as a short-lived public link, which is deleted after the run.
- Human likeness or voice references must go through [Seedance Human Reference Asset](SeedanceHumanReferenceAsset.md). Its own customer-account toggle must match this node's **API Key Provider** setting -- a reference built for one account and used on the other stops the run with an error. Real-person (LivenessFace) references exist only on the customer account.
- Each Draft and Final step is billed separately.
- Reference limits: up to 30 images, 10 videos and 10 audio clips, or 10, 5 and 5 with Seedance 2.5 Flash. Seedance 2.6 has the same limits as Seedance 2.5. Each video and audio clip must be 2 to 30 seconds, and 30 seconds in total. The run stops with a message if you connect more than the counts. The reference lists still accept up to the Seedance 2.5 counts when Flash is selected, so the limit is only checked when the node runs.

## Tasks

| Task | Inputs | Locked settings |
|------|--------|-----------------|
| Text to Video | `prompt` | None |
| First/Last Frame | `first_frame`, `last_frame` | `ratio` is `adaptive` |
| Reference to Video | At least one reference image, video or audio | None |
| Video Editing | At least one reference video | `ratio` is `adaptive`, `duration` is -1 |
| Video Extension | At least one reference video | `ratio` is `adaptive` |

For Video Editing and Video Extension the prompt must say what to do. Editing needs one of: edit, add, delete, remove, modify, replace, change. Extension needs extend or continue.

## Parameters

### model_id

| Model | Resolution | Reference limits (images / videos / audio) | Modes |
|-------|------------|--------------------------------------------|-------|
| Seedance 2.5 (default) | 480p, 720p, 1080p, 4k | 30 / 10 / 10 | Normal, Draft, Final |
| Seedance 2.5 Flash | 480p, 720p | 10 / 5 / 5 | Normal only |
| Seedance 2.6 | 720p, 1080p, 4k | 30 / 10 / 10 | Normal only |

Seedance 2.5 Flash is faster and cheaper. Seedance 2.6 costs about 10% more per token than Seedance 2.5. Task types, ratios, durations and audio generation are the same for all three models. Switching to a model that does not offer the current `resolution` resets it to 720p, and switching to Flash or 2.6 resets `mode` to Normal if it was Draft or Final. The change is logged.

If a value that the selected model does not offer arrives over a connection, such as a `4k` resolution sent to Flash, the node uses the first available choice instead and logs a warning saying so.

### mode

- Normal renders the video in one step at `resolution`.
- Draft renders a 480p preview.
- Final renders a 1080p or 4k video from a finished Draft.

Seedance 2.5 Flash and Seedance 2.6 support Normal only.

Run a Final with the same organization and compatible credentials as the Draft. A Draft ID expires after 14 days. `draft_task_id_output` is filled in when a Draft finishes.

### draft_task_id

Final mode only. Paste the `draft_task_id_output` of a finished Draft run, not its `generation_id`. In Final mode the other settings are hidden and not sent.

### resolution and final_resolution

`resolution` applies in Normal mode, `final_resolution` in Final mode. Seedance 2.5 Flash offers 480p and 720p only, and Seedance 2.6 has no 480p. 1080p and 4k output are 10-bit H.265/HEVC, which some players cannot open. Try VLC or mpv.

### Reference inputs

- In the prompt, refer to media as `@Image 1`, `@Video 1`, `@Audio 1`, in list order.
- Audio can be used on its own.
- Audio cues use `()` for music, `<>` for sound effects, `{}` for dialogue and `【】` for subtitles.

### Auto-Register References

Shown only when **API Key Provider** is **Customer**. Off (the default), every private-asset reference must already be registered in your ModelArk account: one from [Seedance Human Reference Asset](SeedanceHumanReferenceAsset.md) with its own **API Key Provider** on (it registers when it runs), or one picked in [ModelArk Asset Library](ModelArkAssetLibrary.md). A reference that is not registered yet stops the run before anything is sent. On, this node registers such a reference itself, which adds a new asset to your ModelArk account on every run.

### duration

4 to 30 seconds. -1 lets the model choose.

### output_format

`mov` keeps more color precision and is recommended for editing and extension. Otherwise `mp4` plays almost everywhere. Changing the format also changes the extension of `output_file`, unless you typed your own file name.

### return_last_frame

Also saves the last frame as a PNG on `last_frame_url`. Feed it into the `first_frame` of the next run to continue a sequence.
