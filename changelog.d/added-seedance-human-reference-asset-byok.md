- `Seedance Human Reference Asset` gets an **API Key Provider** toggle for your own ModelArk
  account (`BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY`): a group picker (real-person or virtual
  groups, with Refresh) scoped to a project, a name, and a moderation strategy. With it on,
  running the node checks the media against ModelArk's limits, registers it into your account,
  and outputs the registered asset along with its **Asset Id**, **ModelArk Status**, and
  **ModelArk Preview**. Running again with the same media and settings reuses that asset, even
  after reopening the workflow; changing any of them registers a new one.
  `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation` now accept these
  customer-account references -- their own **API Key Provider** setting must match the reference
  node's, and the error for a mismatch names the setting to change. With the toggle off, both
  nodes are unchanged from before this setting existed.
