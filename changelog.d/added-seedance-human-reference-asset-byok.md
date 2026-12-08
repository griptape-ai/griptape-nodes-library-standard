- `Seedance Human Reference Asset` gets an **API Key Provider** toggle for your own ModelArk
  account (`BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY`): a group picker (real-person or virtual
  groups, with Refresh) scoped to a project, a name, and a moderation strategy. Assets register
  into your account, are reusable across generations, and are checked against ModelArk's media
  limits before the run.
  `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation` now accept these
  customer-account references -- their own **API Key Provider** setting must match the reference
  node's, and a real-person reference requires it to be on. With the toggle off, both nodes are
  unchanged from before this setting existed.
