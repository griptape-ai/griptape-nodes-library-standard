- `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation`: with **Auto-Register
  References** on, a run that needs to register a reference now checks for the ModelArk asset
  credential (`BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY`) before the run starts, naming the
  missing secret, instead of failing partway through. The account-mismatch error for a
  private-asset reference also no longer assumes it was built by `Seedance Human Reference
  Asset`, since `ModelArk Asset Library` can build one too.
