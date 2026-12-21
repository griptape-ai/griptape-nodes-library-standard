- `Replace Audio` puts a new soundtrack on a video. Add one or more items to `Audio (or Video)`:
  each is an audio file, or a video whose audio track is used. Several items are layered, and each
  starts at its own `Start Frame`. The picture is unchanged and the result keeps the video's
  length: audio that runs past the end is trimmed and audio that stops short is followed by
  silence. The `stretch_audio` option in the advanced group time-stretches each item to fit from
  its start frame to the end of the video instead, keeping its pitch.
  [#1193](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1193)
