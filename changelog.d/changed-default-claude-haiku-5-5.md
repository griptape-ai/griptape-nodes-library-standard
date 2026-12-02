- `Agent`, `Griptape Cloud Prompt`, `Describe Image`, and `MCP Task` default to Claude Haiku 5.5.
  `MCP Task` now offers it too. A node already saved keeps its model. `Transcribe Audio` with no
  agent connected hands its output agent the default model when it runs, so a saved workflow that
  feeds that agent onward moves from Claude Sonnet 5 to Claude Haiku 5.5.
