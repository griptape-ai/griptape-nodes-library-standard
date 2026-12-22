- Agents and other LLM nodes using an OpenAI Prompt node can use tools and an output schema with
  GPT-5.6 and GPT-6 models. These runs failed before because OpenAI models were called over the Chat
  Completions API, which rejects tools on those models. They now use the Responses API, with
  OpenAI's response storage turned off.
