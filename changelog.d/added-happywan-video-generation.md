- `HappyWan Video Generation` generates video with Alibaba's HappyWan models through the Griptape
  model proxy. One node covers text to video, first and last frame, and reference to video from
  up to 50 images, 10 videos and 10 audio clips, plus editing and extending a video (**Task Type**
  `edit` or `extend`). Videos run 2 to 45 seconds, or `auto`, at 480P, 720P or 1080P. The
  `happywan-prime` model is faster and also renders 4K, in SDR or HDR. `return_last_frame` adds
  the video's final frame as an image output.
  [#2916](https://github.com/griptape-ai/griptape-cloud/issues/2916)
