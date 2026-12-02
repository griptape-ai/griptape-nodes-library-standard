---
description: Shows any value in the workflow with a viewer that fits it, and passes the value through unchanged.
when_to_use: Use it when you want to look at a result and don't want to pick a Display node by type, or when the value is a list, an Agent, or something else that has no Display node of its own.
---

## When to use it

You want to see what is at some point in the workflow. Connect any output to `value` and the node shows it. It also passes the value on, so you can leave it in the middle of a connection. It works like [Dot](DotNode.md), with a viewer.

It replaces picking between [Display Image](../image/DisplayImage.md), [Display Video](../video/DisplayVideo.md), [Display Text](../text/DisplayText.md), [Display JSON](../json/DisplayJson.md) and [Display List](../lists/DisplayList.md) when you don't know or don't care which one fits. Those nodes stay, and some have extras, such as the width and height outputs on Display Image.

## What it shows

The viewer follows the type of what is connected. When the source only says it can produce anything, the node looks at the value instead.

| Value | Viewer |
| ----- | ------ |
| Image, video, audio, 3D model, or splat | The same viewer as the matching Display node |
| Text or a dictionary | Multiline text |
| Number or yes/no | The usual number or checkbox widget |
| List | A grid of thumbnails and text cells |
| Anything else, such as an Agent | The data as JSON |

An empty value shows the placeholder text "The content to display".

## Node size

When a new value arrives, the node resizes to fit it.

- **Image and video.** It reads the file's size and uses the same rule as the editor for a file you drop onto the canvas, with a little less height because this node has no file path field. If the size can't be read, such as an SVG, the node keeps its current size.
- **3D model.** It gets an 800 by 600 viewer, since a model has no pixel size to read.
- **Text and dictionaries.** The height follows the number of lines, wrapped to the node's width, up to a limit. The width stays as it is. This is an estimate, so a very long line or an unusual font can still scroll.

The node resizes only when the fit changes, so a size you set by hand stays put when you rerun with the same value. For text, that means the same number of lines. Opening a saved workflow doesn't resize it, and lists, numbers and empty values leave the size alone.

## Lists

A list shows in the same grid widget as [Select From Grid](../lists/SelectFromGrid.md), with a toolbar:

- **Grid, Masonry, List.** Cards in even squares, cards at their own heights, or one line of text per item. A new list starts as Masonry.
- **Columns.** How many columns the cards use. It is hidden in the List layout.
- **Labels and the `Aa` slider.** Show item labels and set their size.
- **Flatten.** Shown only when the list contains lists. On by default, so each inner item gets its own cell, at any depth. Off shows each inner list as one card of JSON, with images, video and audio shown as their paths. The output keeps the nested lists either way.
- **Copy.** Copies the items as text, one per line. In the List layout each row also has its own copy button when you hover it.
- **Fullscreen.** Steps through the items one at a time.

You can't select items here. To pick items and pass them on, use [Select From Grid](../lists/SelectFromGrid.md).

Image and video cells appear right away and are upgraded to engine previews when the node runs. Layout, column and Flatten choices are not saved with the workflow, so the grid opens with the defaults after you reload.

## Parameters

### value

The value to display. The node adapts its type to what is connected, the way [Dot](DotNode.md) does, and the output carries the same type and the same value. Downstream nodes receive the original object, not the text you see.

### grid

The list as a grid. Shown only when `value` is a list.

### json_view

The value as JSON. Shown only for types that have no viewer of their own, such as an Agent. A value that JSON can't hold, such as an arbitrary object, shows as text.

## Common issues

- **Nothing shows for a list**: The list may be empty. Connect a list with items, or check that the source ran.
- **A nested list looks flat**: Flatten is on. Turn it off in the toolbar to see each inner list as one card.
- **Images show as paths**: The List layout shows one line of text per item. Switch to Grid or Masonry.

In a list, a 3D model or splat shows as a text cell with its file name. An image format that an engine artifact provider registers, such as EXR, shows as the provider's preview once the node runs.
