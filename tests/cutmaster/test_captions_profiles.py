"""L8-E-018 / E-019: caption profiles, WebVTT and chapter text."""

from __future__ import annotations

import pytest

from cutmaster_ai.cutmaster.analysis import captions
from cutmaster_ai.cutmaster.analysis.captions import (
    HORIZONTAL,
    VERTICAL_SHORT,
    CaptionLine,
    build_caption_lines,
    format_youtube_chapters,
    profile_for_format,
    render_srt,
    render_vtt,
    write_vtt,
)
from cutmaster_ai.cutmaster.media.formats import HORIZONTAL as FMT_H
from cutmaster_ai.cutmaster.media.formats import SQUARE
from cutmaster_ai.cutmaster.media.formats import VERTICAL_SHORT as FMT_V


def w(word, start, end):
    return {"word": word, "start_time": start, "end_time": end, "speaker_id": "S1"}


def speak(text, start=0.0, per_word=0.3, gap=0.05):
    """Words of ``text`` spoken back to back from ``start``."""
    out, t = [], start
    for tok in text.split():
        out.append(w(tok, round(t, 3), round(t + per_word, 3)))
        t += per_word + gap
    return out


# --- profile selection ---------------------------------------------------------------------


def test_profile_follows_the_format():
    assert profile_for_format(FMT_H) is HORIZONTAL
    assert profile_for_format(FMT_V) is VERTICAL_SHORT
    assert profile_for_format(SQUARE).max_chars == VERTICAL_SHORT.max_chars
    assert profile_for_format("horizontal") is HORIZONTAL
    assert profile_for_format("no-such-format") is VERTICAL_SHORT


def test_no_profile_is_the_short_form_rules():
    words = speak("one two three four five six seven eight nine ten eleven twelve")
    assert build_caption_lines(words) == build_caption_lines(words, VERTICAL_SHORT)
    assert all(len(ln.text) <= captions.MAX_CHARS for ln in build_caption_lines(words))


# --- horizontal rules ----------------------------------------------------------------------


def test_horizontal_uses_two_lines_of_42():
    words = speak("This is a fairly long sentence that needs two lines on a wide screen.")
    [line] = build_caption_lines(words, HORIZONTAL)
    rows = line.text.split("\n")
    assert len(rows) == 2
    assert all(len(r) <= 42 for r in rows)
    assert " ".join(rows) == "This is a fairly long sentence that needs two lines on a wide screen."


def test_horizontal_never_truncates_text():
    text = (
        "We talked about the first quarter results and what they mean for the plan, "
        "and then about hiring, which is harder than anyone expected this year."
    )
    lines = build_caption_lines(speak(text), HORIZONTAL)
    assert " ".join(ln.text.replace("\n", " ") for ln in lines) == text
    for ln in lines:
        assert all(len(r) <= 42 for r in ln.text.split("\n"))
        assert len(ln.text.split("\n")) <= 2


def test_horizontal_block_is_at_most_seven_seconds():
    words = speak("word " * 30, per_word=0.5, gap=0.05)  # one long unpunctuated run
    lines = build_caption_lines(words, HORIZONTAL)
    assert len(lines) > 1
    assert max(ln.end_s - ln.start_s for ln in lines) <= 7.0 + 1e-9


def test_horizontal_cuts_a_full_block_at_the_sentence_end():
    """A full block is cut at the best break in its back half: here the sentence end."""
    text = "I think that is the right answer. And the other one is wrong because of timing"
    lines = build_caption_lines(speak(text), HORIZONTAL)
    assert lines[0].text.replace("\n", " ").endswith("right answer.")


def test_horizontal_prefers_a_pause_over_a_plain_word_boundary():
    first = speak("the team shipped the new release on Friday", 0.0)  # 8 words
    pause_at = first[-1]["end_time"] + 0.8  # a 0.8 s breath before the next phrase
    second = speak("and everyone went home happy with the result of that long project", pause_at)
    lines = build_caption_lines(first + second, HORIZONTAL)  # too long for one block: cut somewhere
    assert lines[0].text.replace("\n", " ").endswith("on Friday")
    assert lines[1].text.replace("\n", " ").startswith("and everyone")


def test_horizontal_minimum_block_extends_into_the_gap():
    words = [w("Yes.", 0.0, 0.3), w("Absolutely not, never again, ever.", 5.0, 6.5)]
    lines = build_caption_lines(words, HORIZONTAL)
    assert lines[0].text == "Yes."
    assert lines[0].end_s - lines[0].start_s == pytest.approx(0.833, abs=1e-3)
    assert lines[0].end_s <= lines[1].start_s - 0.084 + 1e-9


def test_horizontal_minimum_block_merges_when_there_is_no_room():
    words = [w("Yes.", 0.0, 0.3), w("Right,", 0.32, 0.6), w("okay.", 0.62, 1.0)]
    lines = build_caption_lines(words, HORIZONTAL)
    assert len(lines) == 1
    assert lines[0].text == "Yes. Right, okay."


def test_horizontal_minimum_gap_between_blocks():
    words = [  # two sentences whose words abut
        w("First", 0.0, 0.8),
        w("thing.", 0.8, 1.5),
        w("Second", 1.5, 2.3),
        w("thing.", 2.3, 3.0),
    ]
    lines = build_caption_lines(words, HORIZONTAL)
    assert [ln.text for ln in lines] == ["First thing.", "Second thing."]
    assert lines[1].start_s - lines[0].end_s == pytest.approx(0.084, abs=1e-6)
    assert lines[1].start_s == 1.5  # the word keeps its time; the earlier block gives way


def test_horizontal_orphan_is_given_a_word_or_merged():
    """A cut that would strand one word (``store.``) alone on its own caption does not."""
    text = "we all went down to the shop to see if they had any of the old records in the store."
    lines = build_caption_lines(speak(text, per_word=0.12, gap=0.02), HORIZONTAL)
    assert all(len(ln.text.replace("\n", " ").split()) >= 2 for ln in lines)
    assert " ".join(ln.text.replace("\n", " ") for ln in lines) == text


def test_a_long_pause_ends_a_horizontal_block():
    words = [
        w("Hello", 0.0, 0.4),
        w("there", 0.45, 0.9),
        w("again", 4.0, 4.5),
        w("friend", 4.6, 5.0),
    ]
    lines = build_caption_lines(words, HORIZONTAL)
    assert [ln.text for ln in lines] == ["Hello there", "again friend"]


# --- both profiles -------------------------------------------------------------------------


@pytest.mark.parametrize("profile", [VERTICAL_SHORT, HORIZONTAL])
def test_a_word_longer_than_a_line_is_hard_wrapped(profile):
    long = "A" * (profile.max_chars * 2 + 5)
    lines = build_caption_lines([w("Hi", 0.0, 0.3), w(long, 0.4, 2.4)], profile)
    for ln in lines:
        assert all(len(r) <= profile.max_chars for r in ln.text.split("\n"))
    assert "".join(ln.text.replace("\n", "").replace(" ", "") for ln in lines) == "Hi" + long
    pieces = [ln for ln in lines if set(ln.text) == {"A"}]
    assert len(pieces) == 3
    assert pieces[0].start_s == pytest.approx(0.4)
    assert pieces[-1].end_s >= 2.4 - 1e-9  # the minimum block length may only extend it


@pytest.mark.parametrize("profile", [VERTICAL_SHORT, HORIZONTAL])
def test_angle_brackets_become_square_brackets(profile):
    lines = build_caption_lines([w("<laughs>", 0.0, 0.5), w("okay <b>fine</b>", 0.6, 1.2)], profile)
    text = " ".join(ln.text for ln in lines)
    assert "<" not in text and ">" not in text
    assert "[laughs]" in text and "[b]fine[/b]" in text


def test_a_lone_angle_bracket_is_left_alone():
    [line] = build_caption_lines([w("a", 0.0, 0.2), w("<", 0.3, 0.4), w("b.", 0.5, 0.7)])
    assert line.text == "a < b."


@pytest.mark.parametrize(
    ("seconds", "srt", "vtt"),
    [
        (59.9996, "00:01:00,000", "00:01:00.000"),
        (0.0, "00:00:00,000", "00:00:00.000"),
        (3599.9995, "01:00:00,000", "01:00:00.000"),
        (1.9996, "00:00:02,000", "00:00:02.000"),
    ],
)
def test_timestamps_carry_instead_of_rendering_sixty(seconds, srt, vtt):
    assert captions._format_srt_timestamp(seconds) == srt
    assert captions._format_vtt_timestamp(seconds) == vtt


def test_a_word_ending_at_59_9996_renders_one_minute():
    lines = build_caption_lines([w("end.", 58.0, 59.9996)])
    assert "00:00:58,000 --> 00:01:00,000" in render_srt(lines)


def test_block_duration_is_measured_to_the_incoming_words_end():
    """A word that would push the line past 4 s starts the next one (end, not start, counts)."""
    words = [w("one", 0.0, 1.5), w("two", 1.5, 3.0), w("three", 3.0, 4.5)]
    lines = build_caption_lines(words)
    assert [ln.text for ln in lines] == ["one two", "three"]


# --- WebVTT --------------------------------------------------------------------------------


def test_render_vtt_structure():
    lines = [
        CaptionLine(0.0, 1.0, "Hello world."),
        CaptionLine(61.5, 63.0, "Second\nline & more <x>"),
    ]
    out = render_vtt(lines)
    assert out.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n\n")
    assert "00:01:01.500 --> 00:01:03.000\nSecond\nline &amp; more &lt;x>\n" in out
    assert "," not in out.split("-->")[0]
    assert render_vtt([]) == ""


def test_write_vtt_creates_the_file(tmp_path):
    path = write_vtt([CaptionLine(0.0, 1.0, "Hi.")], tmp_path / "a" / "b.vtt")
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")  # no BOM
    assert data.decode().startswith("WEBVTT\n")
    assert b"\r" not in data


# --- chapter text --------------------------------------------------------------------------


def test_chapters_force_a_zero_first_line_and_drop_close_ones():
    chapters = [
        {"start_s": 12.0, "title": "Intro"},
        {"start_s": 30.0, "title": "Too close to the first"},  # 30 - 0 = 30: kept
        {"start_s": 45.0, "title": "Closer than 30 s to the last"},
        {"start_s": 125.0, "title": "Main point"},
        {"start_s": 3725.0, "title": "Wrap up"},
    ]
    assert format_youtube_chapters(chapters).splitlines() == [
        "00:00 Intro",
        "00:30 Too close to the first",
        "02:05 Main point",
        "1:02:05 Wrap up",
    ]


def test_chapters_accept_the_theme_objects_and_sort_them():
    from cutmaster_ai.cutmaster.analysis.themes import Chapter

    chapters = [
        Chapter(start_s=200.0, end_s=300.0, title="Second"),
        Chapter(start_s=0.0, end_s=200.0, title="  First \n part "),
    ]
    assert format_youtube_chapters(chapters) == "00:00 First part\n03:20 Second"


def test_chapters_empty_and_untitled():
    assert format_youtube_chapters([]) == ""
    assert format_youtube_chapters([{"start_s": 5.0, "title": ""}]) == "00:00 Chapter 1"
