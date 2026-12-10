- `LTX Image to Video Generation` uploads `Input Image` and `Last Frame Image` to Griptape Cloud
  so LTX fetches them by URL, and no longer fails during polling on images over LTX's 7 MB inline
  limit. Images over 15 MB, or not PNG, JPEG or WEBP, are rejected before submitting, as is an image
  over 7 MB when the upload can't run.
  [#1010](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1010)
