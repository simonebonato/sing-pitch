"""Lyrics (docs/lyrics.md): text from LRCLIB or a file, placed on the song's vocal by CTC forced alignment in which
lines not sung in this version are skipped, checked, and kept in the song's folder as lyrics.json. No model and no
network here: the letter log-probabilities are made up, LRCLIB answers from a stand-in."""
import json

import numpy as np
import pytest

from sing_pitch import cli
from sing_pitch.library import Library
from sing_pitch.lyrics import lrclib, store
from sing_pitch.lyrics.align import HOP_S, align
from sing_pitch.lyrics.build import build
from sing_pitch.lyrics.text import letters, lines_of

ALPHABET = "abcdefghijklmnopqrstuvwxyz'"
VOCAB = {"<blank>": 0, **{c: i + 1 for i, c in enumerate(ALPHABET)}}
FRAMES_PER_LETTER = 5                                  # 0.1 s a letter


def sung(segments, frames, seed=0):
    """Log-probabilities of a vocal singing `segments` [(start frame, text)] and silent (blank) elsewhere."""
    rng = np.random.default_rng(seed)
    p = np.full((frames, len(VOCAB)), 1e-4)
    p[:, 0] = 1.0
    for start, text in segments:
        ids = [VOCAB[c] for w in text.split() for c in letters(w)]
        for i, v in enumerate(ids):
            f = slice(start + FRAMES_PER_LETTER * i, start + FRAMES_PER_LETTER * (i + 1))
            p[f] = 1e-4
            p[f, v] = 1.0
    p *= rng.uniform(0.9, 1.1, p.shape)
    return np.log(p / p.sum(axis=1, keepdims=True))


def ids(text):
    return np.array([VOCAB[c] for w in text.split() for c in letters(w)])


# --- text -----------------------------------------------------------------------------------------------------------
def test_lines_of_an_lrc_file_lose_their_time_tags_and_metadata():
    lrc = "[ar:Someone]\n[00:12.30]First line here\n\n[00:15.00] <00:15.00>Second <00:15.40>line\n[00:20.00]\n"
    assert lines_of(lrc) == ["First line here", "Second line"]


def test_letters_are_what_the_aligner_hears():
    assert letters("Perché") == "perche" and letters("don't,") == "don't" and letters("Straße!") == "strasse"
    assert letters("(oh)") == "oh" and letters("-") == "" and letters("2") == ""


# --- LRCLIB ---------------------------------------------------------------------------------------------------------
def test_a_youtube_title_becomes_a_search_without_its_noise():
    assert lrclib.search_query("Scorpions - Wind Of Change (Official Music Video)") == "Scorpions Wind Of Change"
    assert lrclib.search_query("Gianluca Grignani - La Mia Storia Tra Le Dita (Testo/Lyrics)") == \
        "Gianluca Grignani La Mia Storia Tra Le Dita"
    assert lrclib.search_query("Oasis - Live Forever") == "Oasis Live Forever"     # a song's own words stay


def test_lrclib_picks_the_lyrics_closest_in_duration_and_sends_only_the_title():
    asked = []
    results = [dict(id=1, artistName="A", trackName="Song", duration=300.0, plainLyrics="long version"),
               dict(id=2, artistName="A", trackName="Song", duration=201.0, syncedLyrics="[00:01.00]right one"),
               dict(id=3, artistName="A", trackName="Song", duration=200.0, instrumental=True)]
    found = lrclib.find("A - Song (Official Video)", 200, fetch=lambda url: asked.append(url) or
                        json.dumps(results).encode())
    assert found.lrclib_id == 2 and found.lines == ["right one"]
    assert asked == ["https://lrclib.net/api/search?q=A+Song"]


def test_a_long_title_that_finds_nothing_is_followed_by_the_songs_name_alone():
    title = "Dominic Fike covers Cody ChesnuTT's 'Boylife in America' for Like A Version"
    assert lrclib.search_queries(title)[1] == "Boylife in America"
    assert lrclib.search_queries("Guns N' Roses - Don't Cry") == ["Guns N' Roses Don't Cry", "Don't Cry"]
    asked = []
    hit = json.dumps([dict(id=5, artistName="Cody ChesnuTT", trackName="Boylife in America", duration=141.0,
                           plainLyrics="first line")]).encode()
    found = lrclib.find(title, 147, fetch=lambda url: asked.append(url) or (hit if "Boylife+in+America" in url and
                                                                          "covers" not in url else b"[]"))
    assert found.lrclib_id == 5 and len(asked) == 2


def test_no_lyrics_or_no_network_is_a_clear_error():
    with pytest.raises(lrclib.LyricsNotFound):
        lrclib.find("Nothing", None, fetch=lambda url: b"[]")
    def offline(url):
        raise OSError("no network")
    with pytest.raises(lrclib.LyricsNotFound):
        lrclib.find("Song", None, fetch=offline)


# --- alignment ------------------------------------------------------------------------------------------------------
def test_every_sung_line_lands_where_it_is_sung():
    lp = sung([(20, "hello there"), (120, "general kenobi")], 260)
    a = align(lp, [ids("hello there"), ids("general kenobi")])
    assert a.skipped == [False, False]
    assert a.first[0] == 20 and a.first[len(ids("hello there"))] == 120


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_a_line_this_version_does_not_sing_is_skipped_wherever_it_is(missing):
    """Lyrics of another version: a chorus less in the video. Plain forced alignment squeezes the line in."""
    texts = ["first line sung", "second line maybe", "third line sung"]
    starts = [20, 140, 260]
    lp = sung([(s, t) for i, (s, t) in enumerate(zip(starts, texts)) if i != missing], 400)
    a = align(lp, [ids(t) for t in texts])
    assert a.skipped == [i == missing for i in range(3)]
    k = 0
    for i, t in enumerate(texts):
        if i != missing:
            assert a.first[k] == starts[i]
        k += len(ids(t))
    squeezed = align(lp, [ids(t) for t in texts], skip_cost=None)
    assert squeezed.skipped == [False, False, False]                      # without skipping: all placed somewhere


def test_a_line_without_letters_counts_as_skipped():
    lp = sung([(20, "word")], 100)
    a = align(lp, [ids("word"), np.array([], int)])
    assert a.skipped == [False, True]


# --- build, check, store --------------------------------------------------------------------------------------------
def test_build_times_every_word_and_says_the_lyrics_match():
    texts = ["hello there", "general kenobi"]
    lp = sung([(20, texts[0]), (120, texts[1])], 260)
    ly = build(texts, lp, VOCAB, source="file", source_ref={"name": "x.txt"}, aligner="test")
    first, second = ly.lines
    assert [w.text for w in first.words] == ["hello", "there"]
    assert first.words[0].start_s == pytest.approx(20 * HOP_S) and first.words[1].start_s == pytest.approx(
        (20 + 5 * FRAMES_PER_LETTER) * HOP_S)
    assert second.start_s == pytest.approx(120 * HOP_S) and not second.doubtful and ly.verdict == "ok"


def test_lyrics_of_another_song_are_called_a_mismatch():
    lp = sung([(20, "completely different words here")], 300)
    texts = ["nothing like it", "not a single one", "still not", "wrong again"]
    ly = build(texts, lp, VOCAB, source="file", source_ref={}, aligner="test")
    assert ly.verdict == "mismatch"


def test_lyrics_survive_a_round_trip_through_lyrics_json(tmp_path):
    lp = sung([(20, "hello there")], 120)
    ly = build(["hello there", "not sung"], lp, VOCAB, source="lrclib", source_ref={"id": 7}, aligner="test")
    store.save(tmp_path, ly)
    assert store.load(tmp_path) == ly
    assert store.load(tmp_path / "nowhere") is None


# --- the command ----------------------------------------------------------------------------------------------------
class FakeAligner:
    name, blank, vocab = "fake", 0, VOCAB

    def __init__(self, lp):
        self._lp = lp

    def logp(self, vocals):
        return self._lp


def library_with_a_song(home):
    lib = Library(home)
    staging = lib.new_staging()
    (staging / "vocals.wav").write_bytes(b"")
    return lib.commit(staging, dict(source_kind="file", source_key="sha256:x", imported_at="now",
                                    stems_from="separated", separator_model=None, extractor_model="t",
                                    duration_s=6.0), "Someone - Hello There (Official Video)")


def test_the_command_takes_the_lyrics_from_lrclib_and_saves_them(tmp_path, capsys):
    song = library_with_a_song(tmp_path)
    lp = sung([(20, "hello there"), (120, "general kenobi")], 300)
    answer = json.dumps([dict(id=9, artistName="Someone", trackName="Hello There", duration=6.0,
                              plainLyrics="Hello there\nGeneral Kenobi")]).encode()
    assert cli.lyrics_main(["hello"], make_aligner=lambda: FakeAligner(lp), fetch=lambda url: answer,
                           home=tmp_path) == 0
    saved = store.load(song.dir)
    assert saved.source == "lrclib" and saved.source_ref["id"] == 9 and saved.verdict == "ok"
    assert "2 of 2 lines placed" in capsys.readouterr().out
    assert cli.lyrics_main(["hello"], make_aligner=lambda: FakeAligner(lp), fetch=lambda url: answer,
                           home=tmp_path) == 0
    assert "already has lyrics" in capsys.readouterr().out


def test_the_command_takes_pasted_lyrics_from_a_file_and_lists_what_was_not_sung(tmp_path, capsys):
    song = library_with_a_song(tmp_path)
    (tmp_path / "pasted.txt").write_text("Hello there\nA line they do not sing\nGeneral Kenobi\n", encoding="utf-8")
    lp = sung([(20, "hello there"), (140, "general kenobi")], 300)
    assert cli.lyrics_main([song.id, "--file", str(tmp_path / "pasted.txt")],
                           make_aligner=lambda: FakeAligner(lp), home=tmp_path) == 0
    out = capsys.readouterr().out
    assert "not sung in this version: A line they do not sing" in out
    assert store.load(song.dir).source == "file"


def test_an_unknown_song_or_missing_lyrics_is_an_error(tmp_path, capsys):
    library_with_a_song(tmp_path)
    assert cli.lyrics_main(["nope"], home=tmp_path) == 1
    assert cli.lyrics_main(["hello"], fetch=lambda url: b"[]", home=tmp_path) == 1
    assert "--file" in capsys.readouterr().err
