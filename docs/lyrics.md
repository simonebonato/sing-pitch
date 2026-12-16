# Lyrics: the words of a song, timed to its vocal

`sing-pitch lyrics <song>` gives an imported song its **Lyrics**: the text, and for every word the moment it is sung
in *this* version of the song. They are kept in the song's folder as `lyrics.json`, and with Reference: Melody the
window shows them over the bottom of the plot while the song plays.

```
uv run sing-pitch lyrics "vedrai"                      # text from LRCLIB
uv run sing-pitch lyrics "wind of change" --file w.txt # text pasted into a file (plain or LRC)
```

It needs the import extra (`uv sync --extra import`). The first run downloads the aligner model (~1.2 GB) into the
models folder, like the separator's. A 4-minute song then takes about 1.5 minutes on a laptop CPU. Nothing of it runs
while singing.

## The design in one paragraph

The **text** comes from [LRCLIB](https://lrclib.net), a free, open lyrics database (only the song's title and
duration are sent), or from a file the user pasted. The **times never come from LRCLIB**. A CTC model that hears
letters (MMS) runs on the song's separated vocal, and the text's letters are placed on that, in order, by forced
alignment (Viterbi). Lines not sung in this version may be skipped. Then a **check** marks lines it does not trust
and says whether the text belongs to this version at all.

## Why each choice: measured on 9 imported songs

Italian and English, studio, video and live versions. Eight have time-synced lyrics on LRCLIB, which serve as a rough
answer key (a line's start). The scripts are not in the repository; the numbers are below.

### LRCLIB's times are not used

On 5 of the 8 songs, LRCLIB's lines were **1.3 to 4.5 s off** the imported YouTube version, as one constant shift:
another intro. In one song (Wind of Change, the video) the version also has **one chorus less**, so LRCLIB's times
after it are 18 s late. The text is right; the times belong to another release. So the text is always aligned to the
imported vocal.

### MMS forced alignment, not Whisper

| | MMS forced alignment | Whisper small + text matching |
| --- | --- | --- |
| lines within 0.5 s of LRCLIB (after the constant shift), where the text matches the version | **83–100 %** (median error 0.06–0.25 s) | 29–93 % (0.22–1.89 s) |
| time for a 3:41 song (Ryzen 5 5500U, CPU) | ~66 s | ~41 s |
| model | 1.2 GB (`MahmoudAshraf/mms-300m-1130-forced-aligner`) | 464 MB |

Forced alignment is told the words and only has to find *when*; Whisper must first find *what*, and its word times
are coarser. On Wind of Change Whisper matched 46 % of the words, on La donna cannone 51 %. MMS runs through
`transformers` on the torch the import extra already has. `torchaudio` is not used: it ends at 2.11 and the app's
torch is 2.15. `ctc-forced-aligner` is not used either: it needs a C++ compiler to install. The Viterbi is ~60 lines
of numpy (`lyrics/align.py`).

### Skippable lines

Plain forced alignment must place every letter, so lines a version does not sing get squeezed into a moment between
others. `align.py` may leave out a run of lines at `skip_cost` per letter. Measured:

- At skip_cost 6, Wind of Change's three missing chorus lines were skipped. Two sung lines of other songs were also
  skipped (Whisper heard them sung).
- At 7–9 nothing was skipped on any of the 9 songs.
- The lines *after* the missing chorus were placed right either way. Whisper heard 73–100 % of their words where MMS
  put them, 18 s before LRCLIB's version.

So the default is **8**: it costs nothing on these songs and still leaves out whole runs of lines when there is no
room for them at all. Squeezed lines are caught by the check instead.

### The check

Whisper's transcript was the judge here: a line counts as confirmed when Whisper heard at least half of its words
within 1.5 s of where MMS placed it. 270 of the 291 placed lines were confirmed (93 %). Some of the other 21 are
lines Whisper itself missed.

- **Doubtful line:** sung faster than **0.05 s per letter** (squeezed in), or its letters average a log-probability
  below **−5.5**. This catches 48 % of the unconfirmed lines and 1 % of the confirmed ones. A confidence threshold of
  −4 would have caught 24 % and wrongly flagged 7 %, mostly a heavily processed voice (Think Fast).
- **Verdict "mismatch"** (the text is another song's, or very different): fewer than **12 %** of the lines heard
  clearly (log-probability above −2), or more than half skipped or doubtful. Lines heard clearly with the right
  lyrics: 22–100 %. With another song's lyrics: 0–4 %. That was 8 of 8 wrong pairings caught, 0 of 9 right ones
  flagged. Doubtful lines alone caught 1 of 8, because another song's lines still get plausible spacing.
- **Verdict "check":** more than 15 % of the lines skipped or doubtful. Of the 9 songs, only Wind of Change (the other
  version) got it.

## In the window

With Reference: Melody, a row between the plot and the Timeline shows:

- **the line being sung**: the words already sung white, the word being sung yellow, the rest grey;
- **the next line** under it, smaller.

A song without `lyrics.json` shows a one-line hint there instead. The line shows 0.4 s before its first word, so the
eye is there in time. It stays until the next one is due, or 1.2 s after its last word; a line whose last word is still sung stays
past that, but never past the next line's first word (#91). In a pause, the next line
comes up dimmed when it starts within 4 s. A word is lit from its start to the next word's start, so a word before an
instrumental gap used to stay lit through the gap (13 s in one song, #110). Now, once the song's separated vocal has been
quiet for more than 1 s (20 dB or more under the song's singing, the Quiet dip measure over the whole song:
`Melody.quiet_spans`), the row treats it as such a pause: nothing lit, and the line still to be sung comes up dimmed
within 4 s of its next word. Skipped lines are never shown. Doubtful lines are drawn in italics and
dimmed: the words are right, the times may not be.

It follows the song heard, the one under the now-line, the same time as the Timeline's playhead, so it is right at any
Speed, after a jump, in a loop and in a replay. Before Start it shows the line where Start would begin; from Start on it
shows the playhead's song time, also before the tracker's first voice frame (#91: until then it kept that line, 2 s
off for the first ~0.1 s of a Pass whose Lead-in starts before the Section). `tests/test_lyrics_follow_the_song_heard.py`
holds every line on screen within 0.3 s of when it is due on the song heard by the fake output, over a whole song, at
Speed 70 %, through pauses and jumps, across loop Passes and in a replay.

The row has a fixed height and asks for no width. It is shown and hidden with the Timeline, and its height is counted
in the Timeline's room (`MainWindow._show_timeline`). So the window's minimum size is the same in every state, which
the window's rules ask for (#52, #66: a resize under a running Take breaks the sync, #49). A first version lay over the
bottom of the plot instead; it covered the low notes.

## Correcting by hand: the editor

A double-click on the Lyrics row opens the editor, a window beside the main one. It does not block the main window:
the song can play, or a Take run, while lines are moved, and every change shows in the Lyrics row at once.

- **◀ Earlier / Later ▶** (Ctrl+Left / Ctrl+Right) move the selected lines, every word with them, by **Step**
  (0.1 s by default).
- **Not sung** hides the selected lines: this version does not sing them. **Sung** puts lines back, into the gap
  between the placed lines around them, their words spread by letters. Lines put back into the same gap share it in
  order: each gets at least 0.6 s, the rest by letters. Move them after if needed.
- Double-click a line's text to correct it. Its words are spread over the line's own span by their letters.
- **Save** writes `lyrics.json`, and so does **Close**. **Revert** goes back to the last save. Closing never asks a
  question, so nothing can stop the app from closing, or a test, behind a dialog.

A line moved, put back or corrected by hand is no longer doubtful: a person has checked it. Code: `lyrics/edit.py`
(the edits, each returning new Lyrics) and `ui/lyrics_editor.py`. The editor holds the main window only weakly
(`WeakMethod`, like `_FocusKeeper`) and connects bound methods, not lambdas, so no reference cycle keeps a window
alive (the tests' `_no_qt_object_is_left_to_the_cycle_collector`).

## Note starts: the syllables

Notes mode cuts its bars at the singer's **Note starts** (#93), and the Lyrics give them. Each word keeps
`syllable_starts_s`: where each of its syllables starts, which is where the aligner placed the syllable's first letter.
The syllables are found from the letters alone (`lyrics/syllables.py`, pure Python, no dictionary): vowel groups, one
consonant goes to the next syllable, of two or more the last one does unless the pair is a usual onset (zom-bie,
a-pril); a final silent "e" (love, loved, makes) is no syllable. Whether a final "e" is silent is decided once per song
(`lyrics_are_italian`: most words end in a, i or o). It is a rule of thumb, not a dictionary: a wrong cut inside a word
costs nothing when the pitch stays put, because a bar shorter than the Minimum note length merges again.

`lyrics/note_starts.py` turns a Lyrics into the sorted array Melody takes: the syllable starts where known, the word
start where not (a format 1 file, a line the editor re-spread). Skipped and doubtful lines give none, nor does a
"mismatch" Lyrics: their times are not trusted.

Measured on Zombie and Music To My Eyes (the aligner re-run in a QA copy, 2026-12-15): at a Minimum note length of 0.1,
0.15, 0.2, 0.3 s the bars went 456, 328, 263, 202 to 483, 352, 283, 219 on Zombie (+4 to +8 %), and 366, 270, 218, 141
to 403, 304, 249, 153 on Music To My Eyes (+8 to +14 %). Most word starts fall where the pitch changes anyway; the new
bars are the repeated syllables on one pitch.

### Onsets of the voice (#95)

The Lyrics do not split every word, and some songs have no Lyrics. For those the note starts also come from the voice:
`reference/onsets.py` finds the **onsets** of the separated vocal, the moments its level (150 Hz to 5 kHz, a frame every
10 ms) climbs at least 5 dB above the lowest level of the 60 ms before. A held note, vibrato and a fading tail do not
climb; a word, a syllable and a "do, do, do" on one pitch do. Pure numpy, no model: about 0.08 s per minute of song
(Zombie 5 min: 0.4 s, Music To My Eyes 3.3 min: 0.3 s, measured under load 6; again 2026-12-15 under load 3:
0.07-0.08 s per minute on all three QA songs), computed once, the first time the song's
Notes bars are drawn, and kept in the song's folder as `onsets.npz` (with the detector version and the vocal's size and
time, so a re-import or a new detector computes them again). Never while a Take runs: the preview computes them, and
Start and the Take read the cache.

`with_voice` (lyrics/note_starts.py) joins the two. The Lyrics' starts stay as they are. An onset within 0.1 s of one is
that start, and an onset inside a line the Lyrics trust but between its words is dropped (the Lyrics say nobody sings
there). An onset inside a word adds a cut. Where the Lyrics do not know (no Lyrics, a "mismatch", a skipped or doubtful
line) every onset is a note start. The Take records the source in its `note_starts` column: `lyrics` (Takes of #93: the
Lyrics alone, still replayed that way), `voice`, `lyrics+voice`, or empty (pitch alone).

How well it agrees with the aligned Lyrics (no ground truth for the notes is available, so this is agreement, not
accuracy): 61 % (Music To My Eyes) and 75 % (Zombie) of the Lyrics word starts have an onset within 0.1 s, and 67 % and
71 % of the later syllable starts of a word do. About half of the onsets are at no word start (sung vowels re-attacked,
breaths, bleed), and most of those merge away at the Minimum note length.

## Word gaps and Quiet dips

`lyrics/word_gaps.py` turns a Lyrics into the (start, end) song times between one word's end and the next word's start
(at least 0.1 s, across the end of a line too; none across a skipped or doubtful line, a word without times, or a
"mismatch" Lyrics). Scoring version 2 (#97) fed them to Melody's scored mask (`scored_mask(word_gaps=)`): a
low-confidence dip whose middle lies in one was left Unscored instead of filled (dips under 0.3 s between sung frames are
otherwise read as an s, t or breath).

That un-scored sung frames. The aligner ends a word at its last letter, so most of a Word gap is a held vowel or a
consonant. By the #97 measure ("quiet" = the vocal's 25 ms RMS 20 dB or more under the median of the sung frames within
1 s), only 31 % (Zombie) and 18 % (Music To My Eyes) of the frames version 2 newly un-scored were quiet.

Scoring version 3 (now) asks the vocal instead. `reference/vocal_level.py` measures the separated vocal's level (25 ms
RMS every 10 ms, computed once per song, 0.03 s per minute of song, kept as `level.npz`). Inside a short dip, the frames
20 dB or more under the singing within 1 s, for 50 ms or longer, are a **Quiet dip** and stay Unscored; the rest of the
dip is filled as before, and a reliable frame is never un-scored. Word gaps are not used. Tried as an extra condition on
a first version of the rule (a whole dip left unfilled when its median level is quiet, and only when its middle is in a
Word gap), they left the quiet share as it was (Zombie 0.68 against 0.67, Music To My Eyes 0.75 against 0.72) while
un-scoring fewer frames (228 of 542, 87 of 116), and they do nothing on a song without Lyrics.

A Take records `scoring_version` (empty = 1, every short dip filled; 2; 3); a replay and a re-score rebuild the Melody at
the Take's version (`Melody.from_song(song, version)`), so old Takes keep their stretches and scores.

Measured 2026-12-15 on QA copies of Zombie, Music To My Eyes and Tulip (no Lyrics), against version 1:

| | newly unscored frames | of them quiet | scored and quiet frames left (v1) | whole-song oracle, % in tune |
| --- | --- | --- | --- | --- |
| Zombie, version 2 | 868 | 31 % | 374 (640) | 87.09 -> 89.73 |
| Zombie, version 3 | 539 | 92 % | 142 (640) | 87.09 -> 88.23 |
| Music To My Eyes, version 2 | 598 | 18 % | 107 (213) | 84.87 -> 86.81 |
| Music To My Eyes, version 3 | 144 | 96 % | 75 (213) | 84.87 -> 85.34 |
| Tulip, version 3 | 87 | 99 % | 53 (139) | 83.01 -> 83.12 |

The quiet share is close to 1 partly by construction (the rule and the check use the same measure, the check per frame,
the rule per dip); the newly unscored frames sit a median 22-25 dB under the singing, against 14-17 dB for version 2. The
oracle is the song's own vocal as the mic over the whole song, one Take per song, the same frames re-scored at each
version (Notes off). The scored-and-quiet frames that remain are mostly reverb tails above the 0.3 confidence bar.

## lyrics.json

Song times in original-tempo seconds (they hold at any Speed), like `sections.json`. A skipped line keeps its text
with no times. `format` lets a later version refuse a file it does not know instead of misreading it. Format 2 adds
`syllable_starts_s` to each word; a format 1 file is still read (it gives word starts only) and is written as format 2
at the next save. An older app refuses a format 2 file.

```json
{"format": 2, "source": "lrclib", "source_ref": {"id": 38899685, "artist": "Luigi Tenco", "track": "Vedrai Vedrai"},
 "aligner": "mms-300m-1130-forced-aligner", "verdict": "ok", "created_at": "...",
 "lines": [{"text": "Quando la sera me ne torno a casa", "start_s": 11.6, "end_s": 16.2, "skipped": false,
            "confidence": -0.1, "doubtful": false,
            "words": [{"text": "Quando", "start_s": 11.6, "end_s": 12.2, "syllable_starts_s": [11.6, 11.9]}, "..."]}]}
```

## Next

- Make them at import time (opt-out), and add or redo them from the window with pasted text.
- In the editor, a click on a line could jump the song there.
