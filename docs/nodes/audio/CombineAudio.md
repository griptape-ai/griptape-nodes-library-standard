---
description: Mixes up to four audio tracks into one file, with volume and pan for each track.
when_to_use: Use it when you want to layer audio, such as a voice over music and sound effects.
---

## When to use it

Connect audio to one to four tracks, set each track's level, and the node mixes them with ffmpeg. The mix is as long as the longest track. Tracks you leave empty are ignored. At least one track is required.

The default volumes suit a layered mix: track 1 at 1.0, track 2 at 0.5, tracks 3 and 4 at 0.3.

## Parameters

### track1_volume, track2_volume, track3_volume, track4_volume

From 0.0 to 1.0.

### track1_pan, track2_pan, track3_pan, track4_pan

From -1.0 (left) to 1.0 (right), with 0 as center. Panning lowers the opposite channel and keeps the nearer one at full level. A pan of 0 leaves the track as it is.

### output_format

Sets the file format and encoder: MP3, WAV (16-bit PCM), FLAC, AAC (ADTS) or Ogg (Vorbis). Changing the format updates the extension on the output filename.

### quality

For MP3 and AAC, `low`, `medium` and `high` target 128, 192 and 320 kbps. Ogg uses Vorbis quality levels 4, 6 and 9 instead. WAV and FLAC do not use a bitrate preset.

For lossless encoding, choose WAV or FLAC. If an older workflow requests `lossless` with MP3, AAC or Ogg, change the format or choose a quality preset before running it.

### output_file

Where the mix is saved. The default is `mix.mp3`.
