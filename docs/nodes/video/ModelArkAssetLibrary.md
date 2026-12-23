---
description: Browse, preview, and delete private assets already registered in your own ModelArk account.
when_to_use: Use it to reuse an asset you registered earlier, or one created in the ModelArk console, without re-registering it.
---

## When to use it

[Seedance Human Reference Asset](SeedanceHumanReferenceAsset.md) registers media into your own
ModelArk account when it runs, and reuses that asset until its media or settings change. This
node browses what already exists in your own ModelArk account -- including
assets created in the ModelArk console -- and outputs a reference to one of them, ready to connect
to [Seedance 2.0 Video Generation](Seedance20VideoGeneration.md) or
[Seedance 2.5 and 2.6 Video Generation](Seedance25VideoGeneration.md). It never registers a new asset.

## What it needs

Your own ModelArk account: `BYTEPLUS_ACCESS_KEY` and `BYTEPLUS_SECRET_KEY` in Settings → Secrets.
There is no Griptape-account mode -- the Griptape account holds no browsable asset library.
Without both secrets set, the node shows a badge linking to Settings and lists nothing.

Nothing is fetched when you add the node or a workflow loads; until you click **Refresh Assets**,
the node reads "Click Refresh Assets to load your assets." After that it re-lists assets when you
click **Refresh Assets** again, or when you change **Group Type**, **Project**, **Group**,
**Status**, or **Page** -- not when you type into **Name**, which applies on the next
**Refresh Assets**.

## Parameters

### Group Type

"Virtual portraits" (AIGC) or "Real people" (LivenessFace). Changes which groups and assets are
listed below.

### Group

"All groups", plus the groups of the selected type in your account. Changing it re-lists assets
scoped to that group.

### Status

Active (default), Processing, Failed, or All.

### Name

Filters assets by name. Applies on the next **Refresh Assets**, not as you type.

### Page

The page of results to show. A message above **Asset** reports the page and total count.

### Assets

A thumbnail grid of every asset on the current page, each labelled "&lt;name&gt; · &lt;status&gt;".
Click a thumbnail to select that asset; it is the same selection as **Asset** below, which updates
to match. Video assets play on hover, audio assets show a player, and an asset without a preview
shows its type and "no preview". The grid rebuilds whenever the list does -- a filter, page, or
project change, **Refresh Assets**, or a delete. Its thumbnails come from ModelArk's signed preview
URLs, which expire, so they are never saved with the workflow.

### Asset

The matching assets, labelled "&lt;name&gt; · &lt;type&gt; · &lt;status&gt;" (a name shared by two
assets gets a short id suffix so every label stays unique). If the previously selected asset is no
longer in your account, the selection is kept and a badge says so, rather than silently swapping to
a different asset.

### Preview

A read-only preview of the selected asset's media, from ModelArk's own signed URL. That URL expires
after a few hours, so the preview refreshes on **Refresh Assets** and should not be relied on after
a long gap.

### Asset Status (message)

The selected asset's status and moderation strategy.

### Delete Asset

Deletes the selected asset from your ModelArk account. It takes two clicks: the first names the
asset and turns the button destructive ("Delete "&lt;name&gt;" permanently? Click again"); the
second actually deletes it. Changing any filter or the selection in between cancels the pending
delete. Deleting a real-person (LivenessFace) asset also warns that ModelArk will need that person
to verify again in the console before you can re-add them. On success the list refreshes and the
selection clears; on failure the asset keeps its selection and the error appears as a badge.

### asset_reference

A reference to the selected asset, carrying its existing ModelArk id -- connecting it to a Seedance
reference input skips registration entirely. Empty when nothing is selected.

### asset_id

The selected asset's ModelArk id, as a string.
