- LTX Video Alpha Generation checks the frame limit for the video's resolution (3,072 frames up to
  1080p, 2,800 up to 1440p, 720 above that) and a minimum of 1 fps, so clips LTX would reject fail
  before upload. Its price hint now shows LTX's current rates, and it reads only the
  `matte_video_url` and `cutout_video_url` result fields.
  [#1178](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1178)
