- `Topaz Video Upscale` no longer has the `realism` input. Topaz removed it from Astra 2, so the
  slider did nothing. A saved workflow that sets or connects `realism` logs a failed request for it
  when it loads and otherwise loads and runs as before. A connection to `realism` is dropped, so
  remove the node that fed it.
  [#805](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/805)
