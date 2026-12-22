- **Qwen Image Generation**, **Qwen Image Edit**, **WAN Text to Video Generation**, and **WAN Image
  to Video Generation**: `generation_id` stays the Griptape Cloud generation ID after a run, so
  Refresh can retrieve the result. It was replaced with the provider's own ID, which Refresh can't
  look up.
  [#1194](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1194)
