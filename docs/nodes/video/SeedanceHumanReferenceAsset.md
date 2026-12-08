---
description: Packages an image, video or audio file as a private-asset reference for Seedance reference inputs.
when_to_use: Use it when you want to use a human likeness or voice as a Seedance reference and the media must be registered as a provider private asset.
---

## When to use it

You want to use a human likeness or voice, such as an AIGC virtual-portrait image, as a Seedance reference. Seedance treats these as private assets, and plugging the file straight into a reference input does not register it that way. This node wraps the media and marks its kind. Connect the `asset_reference` output to the matching reference input on [Seedance 2.0 Video Generation](Seedance20VideoGeneration.md) or [Seedance 2.5 Video Generation](Seedance25VideoGeneration.md).

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). With **API Key Provider** off (the default), this node registers into Griptape's account and needs provider-asset access -- see below.
- Provider-asset access for your organization. The node checks it the first time you edit it and again before each run. If access is denied, a badge appears on `asset_kind` and the run is blocked, and an admin must request access from Foundry. If the check cannot be completed, you get a warning badge and the run goes ahead.
- Nothing is registered until the generation node runs. It registers the asset with the provider, waits up to about 3 minutes for it to become active, and then uses it.
- This node's **API Key Provider** setting must match the Seedance generation node's: both off (Griptape account), or both on (your ModelArk account). A mismatch, or a real-person reference used with the Griptape account, stops the run with an error.

## Parameters

### asset_kind

Choose Image, Video or Audio. Only the matching input is shown. The output must go to the reference input of the same kind. A mismatch, such as an Image reference in a video input, is reported before the run.

### image / video / audio

The media for the selected kind. If it is empty, `asset_reference` is empty.

### API Key Provider

Off (default): the Griptape account, unchanged from before this setting existed. On: your own ModelArk account (`BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY`), which shows the params below, is reusable across generations, and can hold real-person groups.

### Group (customer account only)

A dropdown of your ModelArk asset groups, labelled "Real person: &lt;name&gt;" for a verified real-person group or "Virtual: &lt;name&gt;" for a virtual-portrait group, plus "New virtual portrait group" (the default: registers into a fresh AIGC group found-or-created at generation time). Refresh re-lists your groups; a group deleted since your last selection is flagged rather than silently swapped for the default, so media is never registered into the wrong group. A real-person group can only be created by verifying in the [ModelArk console](https://console.byteplus.com/ark/region:ark+ap-southeast-1/) -- there is no API for it.

### Project (customer account only)

The ModelArk project this asset registers into (default `default`). The group list is scoped to this project, so changing it refreshes Group.

### Name / Moderation (customer account only)

`Name` is the asset's display name in your ModelArk account. `Moderation` is `Default` or `Skip`, passed through to ModelArk as-is.

### asset_reference

The wrapped media and its kind (and, on the customer account, the group/project/name/moderation to register it with). It updates as soon as you change the kind, media, or any customer-account param, so downstream nodes can preview it without running this node.

## Media limits (customer account only)

ModelArk rejects media outside these limits; the node reports the limit it failed before the run, when it can read the file locally (a data URI or a local path -- not yet for a remote URL):

- Image: each edge 300-6000 px, aspect ratio between 0.4 and 2.5.
- Video: up to 200 MB.
- Audio: up to 15 MB, wav or mp3 only.

Duration is not checked here; ModelArk rejects a bad duration itself, and that reason reaches you through the generation node's error.
