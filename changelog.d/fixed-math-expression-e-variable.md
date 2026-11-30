- **Breaking:** Math Expression with five or more variables reads `e` as the `e` variable, not
  Euler's number. A saved workflow that uses `e` for Euler's number with five or more variables
  now gets the variable's value; write `exp(1)` instead.
  [#1080](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1080)
