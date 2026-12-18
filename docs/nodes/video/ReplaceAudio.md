---
description: Puts a new soundtrack on a video. Layers one or more audio files, or the audio of other videos, each starting at a frame you choose, and leaves the picture untouched.
when_to_use: Use it when you have a finished video and want to give it new sound, such as generated music, a voice-over or sound effects that were made or recorded separately.
---

## When to use it

You have a video and the sound that should go with it. For example, take a generated clip, add a text-to-speech voice-over at frame 0 and a music bed underneath it, and save the result.

The picture is copied, not re-encoded, so it is not touched and the node is fast. The sound the video came with is dropped. To go the other way and pull sound out of a video, use [Extract Audio](ExtractAudio.md).

The result is always as long as the video. See [Length](#length) for what happens when the audio is longer or shorter.

## What it needs

- A video, in `video`.
- At least one item in `audio`. Each item is an audio file, or a video whose audio track is used. An item with no audio track fails with "Audio 2 has no audio track", where 2 is its place in the list.

The ffmpeg run times out after 300 seconds.

## Length

The video sets the length.

- Audio that runs past the end of the video is cut off.
- Audio that stops before the end of the video is followed by silence.
- With `stretch_audio` on, each item is time-stretched to fit instead. See below.

If the node cannot read the video's length, it fails with "Could not read the video's length" instead of guessing.

## Layering

Add more than one item to `audio` to layer them. Each item has a `Start Frame` row that follows it, in the same order. Items are mixed at their own level, so overlapping items add up. There is no volume control. To balance levels first, mix the tracks with [Combine Audio](../audio/CombineAudio.md), which has volume and pan for each track, and connect the result here as one item.

Every item is converted to 48 kHz stereo before the mix, so a mono voice-over and stereo music can be layered in either order. The result is encoded as AAC at 192 kbps, or Opus for a `.webm` video, because webm cannot hold AAC.

Only the first audio stream of an item is used.

## Parameters

### video

The video whose audio is replaced.

### audio

The new audio, as a list. Each item is an audio file or a video. Connect items or type a path.

### audio_offset (Start Frame)

One row for each item in `audio`, added and removed with it. You cannot add, remove or reorder these rows on their own.

The frame of the video at which the item starts, counted from 0 at the video's average frame rate. Leave it empty or 0 to start with the video. It must be 0 or more. With `stretch_audio` off, a frame past the end of the video makes the item silent.

Frames are counted at one rate for the whole video. On variable-frame-rate footage, such as some phone clips, a start frame is only approximate. If the node cannot read the video's frame rate, it fails with "Could not read the video's frame rate" or ffprobe's own error, instead of guessing. The frame rate is only read when an item has a start frame above 0.

If you connect a whole list to `audio`, instead of connecting items to its rows one at a time, the items have no `Start Frame` rows and all start with the video. To give items start frames, connect them to separate rows.

If the two lists ever differ in length, for example in an old saved workflow, the node fails with a message saying so. Delete the audio items and add them again.

### stretch_audio

Off by default, in the advanced group.

When on, each item is time-stretched to fit from its start frame to the end of the video, instead of being cut off or followed by silence. The pitch is kept. Use it when the audio and the video are close in length but do not line up.

An item that starts at or after the end of the video cannot be stretched, and the node fails with "Cannot stretch audio" and its place in the list. For a video used as an audio source, the length of its audio track is used, not the length of its picture.

### output_file

The project path the result is saved to. The default name is `output.mp4`.

### output

The video with the new sound.

This node has no `output_frame_rate` or `processing_speed` setting. Those are hidden because it does not encode video.
