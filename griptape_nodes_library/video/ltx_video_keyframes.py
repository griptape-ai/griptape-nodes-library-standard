"""Keyframe inputs shared by the LTX nodes that guide a video with stills at given times.

Shot Edit (edited stills), Layout to Render (render stills) and Alpha Gen (subject masks) each take
up to a few images, each with a time in seconds from the start of the source video. On the node they
are parallel list parameters, paired by position: row N of the images goes with row N of the times.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import typing

from griptape_nodes.exe_types import core_types

__all__ = [
    "KeyframeSpec",
    "check_keyframe_times",
    "is_blank",
    "keyframe_rows",
    "nearest_frame",
    "optional_numbers",
    "pair_keyframes",
]


@dataclasses.dataclass(frozen=True)
class KeyframeSpec:
    """How one node names and limits its keyframes, for the checks and their messages."""

    # The endpoint as users see it, such as "Shot Edit".
    endpoint: str
    max_keyframes: int
    # The latest time accepted, in seconds, or None for no upper limit.
    max_time_seconds: float | None
    images_label: str
    times_label: str
    # What one image is, as in "Connect an edited image to every row".
    image_noun: str
    # What the images are, plural, as in "Shot Edit takes up to 3 edited stills".
    stills_noun: str
    # What one entry is called in messages, as in "Keyframe 2 has no time".
    item_noun: str = "keyframe"
    # Whether at least one image is required, and the message when none is connected.
    required: bool = True
    missing_message: str = ""


def is_blank(value: typing.Any) -> bool:
    """Whether a list row is unset. An unset row of a list reads as an empty list, not None."""
    return value is None or value == [] or (isinstance(value, str) and not value.strip())


def nearest_frame(seconds: float, frame_rate: float, frames: int, *, max_seconds: float | None = None) -> int:
    """Return the index of the source frame a keyframe time maps to.

    This is the nearest frame, with halves rounding up (not Python's `round`, which rounds halves to
    even). A time after the last frame maps to the last frame. The clamp is skipped when the frame count
    is unknown.
    """
    # A huge time would overflow the product, and anything past the longest allowed clip is the last frame anyway.
    if max_seconds is not None:
        seconds = min(seconds, max_seconds)
    frame = math.floor(seconds * frame_rate + 0.5)
    return min(frame, max(frames - 1, 0)) if frames > 0 else frame


def _with_article(noun: str) -> str:
    return f"an {noun}" if noun[:1].lower() in "aeiou" else f"a {noun}"


def _keyframe_time(raw_time: typing.Any, index: int, spec: KeyframeSpec) -> float:
    item = spec.item_noun
    if is_blank(raw_time):
        msg = f"{item.capitalize()} {index} has no time. Set a time in seconds on every row of '{spec.times_label}'."
        raise core_types.NodeError(msg)
    try:
        seconds = float(raw_time)
    except (TypeError, ValueError) as e:
        msg = f"The time for {item} {index} must be a number of seconds. It's set to {raw_time!r}."
        raise core_types.NodeError(msg) from e
    limit = spec.max_time_seconds
    if not math.isfinite(seconds) or seconds < 0 or (limit is not None and seconds > limit):
        bounds = f"between 0 and {limit:g} seconds" if limit is not None else "0 seconds or more"
        msg = f"The time for {item} {index} must be {bounds}. It's set to {raw_time!r}."
        raise core_types.NodeError(msg)
    return seconds


def pair_keyframes(images: typing.Any, times: typing.Any, spec: KeyframeSpec) -> list[tuple[typing.Any, float]]:
    """Pair the keyframe images with their times, in the order given.

    The two lists must be the same length, so row N of each describes keyframe N. The one exception
    is the common case: a single image with no time set (or one empty time row) is a keyframe at time 0.

    Raises a NodeError naming the problem when a required image is missing, there are too many images,
    an image or time is missing, the lists differ in length, or a time is out of range. With no images
    and no times, an optional keyframe list is empty.
    """
    image_values = list(images) if isinstance(images, (list, tuple)) else []
    time_values = list(times) if isinstance(times, (list, tuple)) else []

    if not image_values:
        if spec.required:
            raise core_types.NodeError(spec.missing_message)
        if any(not is_blank(value) for value in time_values):
            msg = (
                f"'{spec.times_label}' has times set but '{spec.images_label}' has no images. Connect an image for "
                f"each time, or clear the times."
            )
            raise core_types.NodeError(msg)
        return []
    if len(image_values) > spec.max_keyframes:
        msg = f"{spec.endpoint} takes up to {spec.max_keyframes} {spec.stills_noun}; you connected {len(image_values)}."
        raise core_types.NodeError(msg)
    # A single image with no time set, or one empty time row, is a keyframe at time 0.
    if len(image_values) == 1 and (not time_values or (len(time_values) == 1 and is_blank(time_values[0]))):
        time_values = [0.0]
    if len(image_values) != len(time_values):
        msg = (
            f"'{spec.images_label}' has {len(image_values)} image(s) but '{spec.times_label}' has {len(time_values)} "
            f"time(s). Give each {spec.image_noun} its own time in seconds, in the same order."
        )
        raise core_types.NodeError(msg)

    pairs: list[tuple[typing.Any, float]] = []
    for index, (image, raw_time) in enumerate(zip(image_values, time_values, strict=True), start=1):
        if is_blank(image):
            msg = (
                f"{spec.item_noun.capitalize()} {index} has no image. Connect {_with_article(spec.image_noun)} to "
                f"every row of '{spec.images_label}'."
            )
            raise core_types.NodeError(msg)
        pairs.append((image, _keyframe_time(raw_time, index, spec)))
    return pairs


def optional_numbers(
    values: typing.Any, count: int, *, label: str, minimum: float = 0.0, maximum: float | None = None
) -> list[float | None]:
    """Read an optional list of numbers that parallels `count` keyframes; a blank row is None.

    An empty list is `count` Nones. Raises a NodeError when the list has more rows than keyframes, or a
    row is not a finite number from `minimum` to `maximum` (no upper limit when None).
    """
    rows = list(values) if isinstance(values, (list, tuple)) else []
    # Blank rows past the last keyframe are unused, not extra values.
    while len(rows) > count and is_blank(rows[-1]):
        rows.pop()
    if len(rows) > count:
        msg = f"'{label}' has {len(rows)} row(s) but there are only {count} keyframe image(s). Remove the extra rows."
        raise core_types.NodeError(msg)
    numbers: list[float | None] = []
    for index, raw in enumerate(rows, start=1):
        if is_blank(raw):
            numbers.append(None)
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError) as e:
            msg = f"Row {index} of '{label}' must be a number. It's set to {raw!r}."
            raise core_types.NodeError(msg) from e
        if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
            bounds = f"{minimum:g} or more" if maximum is None else f"between {minimum:g} and {maximum:g}"
            msg = f"Row {index} of '{label}' must be {bounds}. It's set to {raw!r}."
            raise core_types.NodeError(msg)
        numbers.append(number)
    numbers.extend([None] * (count - len(numbers)))
    return numbers


def _flatten(value: typing.Any) -> collections.abc.Iterator[typing.Any]:
    for item in value:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            yield item


def _row_items(value: typing.Any) -> list[typing.Any]:
    """The entries one row contributes to its list.

    A row wired to a list contributes each of that list's items, in place. An unset row (None, or an empty
    list) stays one blank entry, so every later row keeps its position.
    """
    if isinstance(value, (list, tuple)):
        items = list(_flatten(value))
        if items:
            return items
    return [value]


def keyframe_rows(node: typing.Any, name: str, *, label: str | None = None) -> list[typing.Any]:
    """Return a list parameter's entries in order, keeping unset rows as blanks.

    `get_parameter_value` on a list drops unset rows, which would shift every later row out of step with the
    other list. Reading each row by position keeps the pairing, so a blank row is reported, and a row wired to
    a list is expanded in place.

    A list fed whole by a connection is read from its own value, not through `get_parameter_value`, which
    appends the list's rows to it and keeps a whitespace-only row as an item. Its rows may only be blank: a
    connected list that also has rows set by hand is refused, because each item could end up with the wrong
    partner. A single value on the list itself, where a list belongs, is refused too, rather than read as
    no entries.
    """
    parameter = node.get_parameter_by_name(name)
    if not isinstance(parameter, core_types.ParameterList):
        return []
    shown = label or name.replace("_", " ")

    # What a connection, or a saved workflow, put on the list itself.
    header = node.parameter_values.get(name)
    if header is not None and not isinstance(header, list) and not is_blank(header):
        msg = (
            f"'{shown}' holds a single value ({header!r}), but it takes a list. Connect a list to it, or add a row "
            "for each item."
        )
        raise core_types.NodeError(msg)

    rows = [
        item for child in parameter.get_child_parameters() for item in _row_items(node.get_parameter_value(child.name))
    ]
    # An engine helper with no public equivalent. Called directly so that a rename fails loudly here,
    # instead of quietly pairing keyframes wrongly.
    if not node._has_connected_whole_list_value(parameter):  # noqa: SLF001
        return rows
    if any(not is_blank(row) for row in rows):
        msg = (
            f"'{shown}' has a list connected to it and rows set by hand. The rows can't be told apart from "
            "the connected list, so each item may end up with the wrong partner. Use one or the other."
        )
        raise core_types.NodeError(msg)
    # Resolved the way `get_parameter_value` does, so an object held in the engine's cache comes back as itself.
    return list(node.local_objects.resolve_if_held(header, parameter_name=name, node_name=node.name))


_PAST_THE_END_WARNING = (
    "A {item} is past the end of the clip, as far as the node can tell, because the clip's length is only "
    "estimated. LTX counts a time past the end as the last frame, and rejects two {item}s on one frame. "
    "The run goes ahead."
)


def check_keyframe_times(  # noqa: PLR0913
    times: list[float],
    *,
    frame_rate: float,
    frames: int,
    frames_exact: bool,
    timing_uncertain: bool,
    spec: KeyframeSpec,
    warn: collections.abc.Callable[[str], None],
) -> None:
    """Check the keyframe times against each other and the clip.

    Two keyframes at the very same time are always an error. Two that fall on the same frame are an
    error when the answer is certain: the frame timing is constant, and either they share a frame
    before clamping or the frame count is exact. When the timing is uncertain (a dropped frame, a
    variable frame rate), or the collision only comes from clamping a time past an estimated end, it is
    a warning through `warn`.

    A time after the last frame is not an error: the API maps it to the last frame, so two such times
    share a frame, and so does one time at the last frame and another after it. Times are clamped
    to the last frame whether the count is exact or estimated. A time past the end of an estimated
    count is a warning, because the clip may be longer than the node thinks.

    Pass a `frame_rate` of 0 when it is unknown, to check only for repeated times.
    """
    item = spec.item_noun
    if len(set(times)) != len(times):
        msg = f"Two {item}s have the same time. Each {item} must be at a different time."
        raise core_types.NodeError(msg)
    if frame_rate <= 0:
        return

    limit = spec.max_time_seconds
    # The API maps each time to the nearest source frame (halves round up), and a time after the
    # last frame to the last frame. It rejects two keyframes on one frame.
    mapped = [nearest_frame(seconds, frame_rate, frames, max_seconds=limit) for seconds in times]
    if len(set(mapped)) == len(mapped):
        if (
            not frames_exact
            and frames > 0
            and any(nearest_frame(seconds, frame_rate, 0, max_seconds=limit) > frames - 1 for seconds in times)
        ):
            warn(_PAST_THE_END_WARNING.format(item=item))
        return
    # Times that share a frame before any clamping collide whatever the clip's length, so with steady
    # timing that is certain even on an estimated count. Only a collision that comes from clamping a
    # time past an estimated end depends on the count.
    unclamped = [nearest_frame(seconds, frame_rate, 0, max_seconds=limit) for seconds in times]
    collides_unclamped = len(set(unclamped)) != len(unclamped)
    if not timing_uncertain and (frames_exact or collides_unclamped):
        msg = (
            f"Two {item}s fall on the same frame of the source clip ({frame_rate:.2f} fps). "
            f"Space the {item} times at least one frame apart."
        )
        raise core_types.NodeError(msg)
    reason = (
        "frame timing is not constant"
        if timing_uncertain
        else "length is only estimated, so a time past its end counts as the last frame"
    )
    warn(
        f"Two {item}s may fall on the same frame of the source clip, and LTX rejects that. The node can't "
        f"tell for sure, because the clip's {reason}. The run goes ahead. Space the {item} times "
        "further apart if LTX rejects it."
    )
