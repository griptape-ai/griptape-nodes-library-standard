- LTX Layout to Render, Shot Edit and Compositing check a video that arrives inline (as a data URI)
  against LTX's limits, as they do a video from a file. The inline video was too long for ffprobe's
  command line, so the checks were skipped without a message. It is now read from a temporary file that
  is removed afterwards.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
