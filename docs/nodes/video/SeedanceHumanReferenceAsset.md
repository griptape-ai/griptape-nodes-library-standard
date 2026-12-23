---
description: Packages an image, video or audio file as a private-asset reference for Seedance reference inputs.
when_to_use: Use it when you want to use a human likeness or voice as a Seedance reference and the media must be registered as a provider private asset.
---

## When to use it

You want to use a human likeness or voice, such as an AIGC virtual-portrait image, as a Seedance reference. Seedance treats these as private assets, and plugging the file straight into a reference input does not register it that way. This node packages the media as a private-asset reference of the chosen kind. Connect the `asset_reference` output to the matching reference input on [Seedance 2.0 Video Generation](Seedance20VideoGeneration.md) or [Seedance 2.5 and 2.6 Video Generation](Seedance25VideoGeneration.md).

## What it needs

- A Griptape Nodes license or a Griptape Cloud API key (`GT_CLOUD_API_KEY`). With **API Key Provider** off (the default), this node registers into Griptape's account and needs provider-asset access -- see below.
- Provider-asset access for your organization. The node checks it the first time you edit it and again before each run. If access is denied, a badge appears on `asset_kind` and the run is blocked, and an admin must request access from Foundry. If the check cannot be completed, you get a warning badge and the run goes ahead.
- When the asset is registered depends on the account:
  - **API Key Provider** off (Griptape account): nothing is registered until the generation node runs. It registers the asset with the provider on every run, waits up to about 3 minutes for it to become active, and then uses it.
  - **API Key Provider** on (your ModelArk account): running this node registers the media into your account and waits up to about 3 minutes for it to become active. Running it again with the same media, group, project, name and moderation reuses that asset instead of adding another, including after you save and reopen the workflow. Changing any of them registers a new asset on the next run. If ModelArk rejects the media, the run fails with ModelArk's reason.
- This node's **API Key Provider** setting must match the Seedance generation node's: both off (Griptape account), or both on (your ModelArk account). A mismatch stops the run with an error.

## Parameters

### asset_kind

Choose Image, Video or Audio. Only the matching input is shown. The output must go to the reference input of the same kind. A mismatch, such as an Image reference in a video input, is reported before the run.

### image / video / audio

The media for the selected kind. If it is empty, `asset_reference` is empty.

### API Key Provider

Off (default): the Griptape account, unchanged from before this setting existed. On: your own ModelArk account (`BYTEPLUS_ACCESS_KEY` / `BYTEPLUS_SECRET_KEY`), which shows the params and outputs below. The node registers the asset itself when it runs, so the asset is reusable across generations, and the account can hold real-person groups.

### Group (customer account only)

A dropdown of your ModelArk asset groups, labelled "Real person: &lt;name&gt;" for a verified real-person group or "Virtual: &lt;name&gt;" for a virtual-portrait group, plus "New virtual portrait group" (the default: registers into a fresh AIGC group found-or-created when this node runs). Refresh re-lists your groups; a group deleted since your last selection is flagged rather than silently swapped for the default, so media is never registered into the wrong group. After you reopen a workflow, choosing a group before you click Refresh blocks the run until you refresh and choose again, because the node cannot yet tell which group the name means. A real-person group can only be created by verifying in the [ModelArk console](https://console.byteplus.com/ark/region:ark+ap-southeast-1/) -- there is no API for it.

### Project (customer account only)

The ModelArk project this asset registers into (default `default`). The group list is scoped to this project, so changing it refreshes Group.

### Name / Moderation (customer account only)

`Name` is the asset's display name in your ModelArk account. `Moderation` is `Default` or `Skip`, passed through to ModelArk as-is.

### asset_reference

On the Griptape account: the media and its kind, which the generation node registers. It updates as soon as you change the kind or media, so downstream nodes can preview it without running this node.

On the customer account: after a run, the registered asset (`asset://<asset id>`), which the generation node uses as-is with **Auto-Register References** off. Before the first run, or after you change the media or a customer-account param, it is the unregistered media until this node runs again.

### Asset Id / ModelArk Status / ModelArk Preview (customer account only)

Filled in when a run registers or reuses the asset. `Asset Id` is the asset's ModelArk id. `ModelArk Status` reads "Registering in your ModelArk account..." while it registers, then "Registered" or "Already registered" with the status ModelArk lists for the asset. `ModelArk Preview` is ModelArk's own copy of a registered image.

## Media limits (customer account only)

ModelArk rejects media outside these limits; the node reports the limit it failed before the run, when it can read the file locally (a data URI or a local path -- not yet for a remote URL):

- Image: each edge 300-6000 px, aspect ratio between 0.4 and 2.5.
- Video: up to 200 MB.
- Audio: up to 15 MB, wav or mp3 only.

Duration is not checked here; ModelArk rejects a bad duration itself, and that reason reaches you through this node's error when it registers the asset.
