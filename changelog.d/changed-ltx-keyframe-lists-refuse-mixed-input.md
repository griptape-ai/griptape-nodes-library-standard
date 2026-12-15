- **Breaking:** `LTX Shot Edit` refuses a keyframe list that is connected as a whole and also has rows
  set by hand, or that holds a single value where a list belongs, and the run stops with a message. The
  rows were appended to the connected list with blank ones dropped, which could pair an image with
  another one's time or strength. Use a connected list or rows, not both. A row wired to a list now
  fills that row and the next ones in place. `LTX Layout to Render` and `LTX Alpha Gen` follow the same
  rule.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
