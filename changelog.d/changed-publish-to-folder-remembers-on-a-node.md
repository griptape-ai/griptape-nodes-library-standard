- "Publish to Folder" now remembers the output directory on a hidden `Folder Configuration` node
  that it adds to the workflow on the first publish, and saves the workflow so the directory is
  kept. Workflows published before this still open the dialog on their old directory. Needs engine
  0.116.0 or later.
  [#5179](https://github.com/griptape-ai/griptape-nodes-engine/issues/5179)
