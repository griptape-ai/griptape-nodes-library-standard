- **Seedance 2.5** and most other Griptape Cloud video and audio nodes, plus the Flux, Qwen, and
  Topaz image nodes, keep trying for about 2 minutes when a finished generation's media isn't
  available, instead of failing on the first try. If it still can't be retrieved, the error says to
  click Refresh rather than run the node again, which bills a new generation.
  [#1194](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1194)
