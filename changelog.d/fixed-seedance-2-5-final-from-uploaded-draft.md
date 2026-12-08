- Seedance 2.5 Video Generation renders a Final from a Draft whose reference media was uploaded from
  a local file. The Draft deleted those uploads when it finished, so some of its Finals failed with
  `InvalidParameter: Bad Request`. A Draft that does not fail now keeps them in your Griptape Cloud
  bucket, including one recovered with Refresh after it timed out.
  [#1148](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1148)
