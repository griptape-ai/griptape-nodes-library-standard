- `Seedance 2.0 Video Generation` and `Seedance 2.5 Video Generation` get an **Auto-Register
  References** setting, visible only when their **API Key Provider** toggle is on. Off (the
  default), every private-asset reference must already be registered in your ModelArk account --
  from `Seedance Human Reference Asset` with its own **API Key Provider** on, or picked in
  `ModelArk Asset Library` -- and one that isn't stops the run before it starts. On, the node
  registers such a reference itself, adding a new asset to your ModelArk account on every run;
  a missing `BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY` is then reported before the run starts.
