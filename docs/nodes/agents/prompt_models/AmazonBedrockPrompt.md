---
description: Sets up an Amazon Bedrock model for an Agent to use.
when_to_use: Use it when you want an Agent to run on a model hosted in your AWS account through Bedrock.
---

## When to use it

Choose a Bedrock model and connect `prompt_model_config` to the `model` input of an [Agent](../Agent.md). When the node runs, it opens an AWS session so bad credentials fail here with a clear message.

You need three secrets saved in Settings: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION`. The workflow will not run without them.
## Parameters

### model

A text field that suggests common models. It starts at `us.anthropic.claude-opus-5-5`, and you can type any Bedrock model ID. Claude 4.x and later and DeepSeek R1 need the `us.` prefix because they are only available through cross-region inference profiles. Older Claude 3 IDs, and listed Claude IDs without the prefix, are replaced with the current equivalent and a notice tells you to save the workflow. A model your license does not permit is flagged, and the run fails if it is selected.

### max_tokens

This node starts with 8192. Claude 5 models think before answering and that counts toward the limit, so raise it if replies are cut off. Lower it for models with a smaller limit: the Llama 3 models allow at most 2048, and Titan Text models have low limits too. Bedrock tends to fail when no limit is set, so avoid zero or less.

### use_native_tools

Leave it on if the agent uses tools. Tool use through prompting is not supported, so an agent with tools fails when this is off.

This node has no `seed`, `min_p` or `top_k` setting.
