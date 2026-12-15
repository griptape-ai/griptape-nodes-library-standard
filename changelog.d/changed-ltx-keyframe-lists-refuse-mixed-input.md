- LTX Shot Edit, Layout to Render and Alpha Gen refuse a keyframe or mask list that is connected as a
  whole and also has rows set by hand, or that holds a single value where a list belongs. The rows were
  appended to the connected list with blank ones dropped, which could pair an image with another one's
  time or strength. A row wired to a list now fills that row and the next ones in place. Use a connected
  list or rows, not both.
  [#1190](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1190)
