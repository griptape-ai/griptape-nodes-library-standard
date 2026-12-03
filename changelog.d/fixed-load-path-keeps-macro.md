- **Breaking:** `Load Image`, `Load Video`, `Load Audio` and `Load 3D` keep macros such as `{outputs}`
  in their **File Path or URL** output after a run, so a saved workflow no longer stores an absolute
  path. Nodes wired to **File Path or URL** now receive the macro, including any workflow variables in
  it, instead of the absolute path. If one needs the absolute path, put `Resolve Macro Path` in
  between. Changing a variable used in the path no longer re-runs the loader on its own.
  [#704](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/704)
