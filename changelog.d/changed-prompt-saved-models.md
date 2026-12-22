- **Breaking:** Amazon Bedrock Prompt follows your license's model rules, which it ignored before. If
  your license blocks Bedrock models, ask your admin to allow the ones your workflows use. The
  provider Prompt nodes also run a saved model that isn't in their list, such as `claude-opus-4-6`,
  instead of replacing or refusing it. To use another model, pick it on the node; if your license
  allows only named models, the saved one has to be allowed too.
  [#1223](https://github.com/griptape-ai/griptape-nodes-library-standard/issues/1223)
