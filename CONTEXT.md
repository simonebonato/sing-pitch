# Sing Pitch App

The language of Simone's personal singing app: it shows his live voice pitch against a Reference and logs how in tune each Take was. Voice only; guitar is out of scope for now.

## Language

**Take**:
One recording from Start to Stop, scored and saved with its raw pitch line.
_Avoid_: session, recording, attempt

**Reference**:
What "in tune" is measured against. Exactly one of three: Nearest note, Key, Melody.
_Avoid_: target, mode

**Nearest note**:
The Reference where each sung moment is compared with the closest equal-tempered note, like a tuner.
_Avoid_: tuner mode, free mode

**Key**:
The Reference where notes outside a key Simone picks are flagged; may play a Drone.
_Avoid_: scale mode

**Melody**:
The Reference where the voice is compared, in sync, with the pitch line extracted from a song's vocal stem while its Backing plays.
_Avoid_: song mode, karaoke

**Lyrics**:
A song's words, each timed to the moment it is sung in the imported version (lyrics.json); the text comes from LRCLIB or is pasted, the times always from the song's own vocal.
_Avoid_: karaoke, subtitles, text

**Backing**:
The song with its vocal removed, played in headphones during a Melody Take.
_Avoid_: instrumental, accompaniment

**Guide vocal**:
The original singer's isolated vocal, optionally played with the Backing during a Melody Take at a volume Simone sets.
_Avoid_: original voice, vocal track

**Section**:
A stretch of a song between a start and an end point, marked by Simone on the timeline and optionally saved by name.
_Avoid_: part, region, loop

**Pass**:
One time through a looped Section; each Pass is scored and saved as its own Take.
_Avoid_: repetition, loop iteration

**Lead-in**:
The ~2 s of song played before a Section's start on every Pass, never scored.
_Avoid_: pre-roll, count-in

**Speed**:
The playback tempo of the song as a percentage of the original (50–120 %), with pitch unchanged.
_Avoid_: tempo, rate

**Drone**:
A held key note played in headphones during a Key Take.

**Unscored stretch**:
A part of a Melody where the extracted reference pitch is unreliable and is not filled in; shown greyed out and left out of every score. A short dip in the reference (under 0.3 s of unreliable frames between two sung ones) is filled in as an s, t or breath and stays scored, except where it is a **Quiet dip**.
_Avoid_: gap (a Word gap is the Lyrics' own term), ignored part

**Quiet dip**:
Inside a short dip of the reference, 50 ms or more where the song's separated vocal is 20 dB or more under the singing around it (the median level of the reliable frames within 1 s): nobody sings there, so it stays an Unscored stretch. The level is the vocal's 25 ms RMS every 10 ms (`reference/vocal_level.py`), computed once per song and kept in `level.npz`; Melody's scored mask takes it as one input (`scored_mask(vocal_db=)`). A reliable frame is never un-scored by it.
_Avoid_: pause (that is the song's Pause), silence, gap

**Word gap**:
The song time between one word's end and the next word's start in the song's Lyrics, at least 0.1 s long (`lyrics/word_gaps.py`). The aligner ends a word at its last letter, so most of a Word gap is still sung (a held vowel, a consonant): it does not say the singer stopped, and scoring no longer uses it. Scoring version 2 left a dip whose middle lies in a Word gap unscored (`scored_mask(word_gaps=)`); its Takes replay and re-score that way.
_Avoid_: pause, silence

**Scoring version**:
Which rule cut a Melody Take's Unscored stretches, recorded with the Take (`scoring_version`) so its replay and re-score have the same stretches and its saved score stays: empty = 1, every short dip filled; 2 = a dip in a Word gap left unscored; 3 (now) = a Quiet dip left unscored.

**Octave shift**:
The whole-octave offset between Simone's voice and the original singer, chosen per Phrase (Auto) or pinned by Simone for the whole Take.

**Phrase**:
A run of singing between pauses of about half a second or more; the unit an Auto Octave shift is chosen for.
_Avoid_: line, segment

**Notes mode**:
A view and scoring mode where the reference melody is shown and scored as flat note bars on exact semitones instead of the continuous line. A bar is cut where the pitch changes and at each **Note start**, so syllables repeated on one pitch are separate bars; a song without Lyrics is cut at the voice's onsets and by pitch.
_Avoid_: piano roll, discrete mode, simplified view

**Minimum note length**:
The Notes-mode setting (0.1–4 s in steps of 0.05 s, or one note per reference Phrase) below which melody movements merge into the neighbouring note; each note takes the semitone the singer holds longest. A bar between two Note starts that is shorter than this merges too. It is a floor against blips, not the way the bars are cut. A song opens at the length the singer set for it, else at its **suggested** length, else at 0.15 s. The suggestion is computed once per song (`Melody.suggested_min_note_s`): the longest length, 0.1–0.3 s, at which the bars still follow the reference line within 64 cents on average; it is kept in `player.json` beside the singer's value, never in its place, and marked under the slider. A value the singer set is never replaced by a suggestion.
_Avoid_: threshold, interval

**Note start**:
A song time where the singer starts a new word or syllable. Melody's Notes segmentation takes them as one input (`Melody.notes(min_note_s, note_starts=)`: a sorted array of song times); a cut is allowed at each, even where the pitch does not change. They come from the song's Lyrics (a syllable's start is where the aligner placed its first letter) and from the **onsets** of its vocal where the Lyrics do not decide: no Lyrics, or inside a word the Lyrics do not split. A Take saved in Notes mode records `note_starts` as `lyrics`, `voice` or `lyrics+voice` (what its bars were cut at), so its replay and re-score have the same bars.
_Avoid_: beat

**Onset**:
A new attack in the separated vocal: a moment where its level climbs at least 5 dB above the 60 ms before (`reference/onsets.py`). Computed once per song, kept in `onsets.npz`, and never while a Take runs. An onset is a note start only where the Lyrics do not already give one.
_Avoid_: word start (that is the Lyrics')

**Guide lines**:
Faint copies of the reference melody one octave above and below the active Octave shift.

**Band**:
How far from the Reference a moment is: green within the Tolerance (default ±25 cents), yellow up to twice it (±50), red beyond.
_Avoid_: zone, tolerance

**Tolerance**:
How far from the target pitch still counts as in tune, set by Simone (±10 to ±100 cents, default ±25); it sets the green Band, and yellow reaches twice the Tolerance.
The plot shows it as a soft band of the Melody's blue around the Melody line (and the note bars), broken where the line is, with no band on the Guide lines; it grows and shrinks with the slider, and a replay shows the Tolerance its Take was saved with. With Melody and a song chosen the plot already shows the Melody preview (the reference around where Start would begin, with the band) before any Take, so the band follows the slider while Simone sets it. A click or a drag on the Timeline and the arrow keys move that preview (and its Lyrics line) to another time before Start; a Take then begins where the preview stands, or at the Section's start when a Section is set.
_Avoid_: range, threshold, leniency

**Listen**:
Playing the song from where the preview stands, with the Backing and the Guide vocal at the set volumes and Speed, and no Take: nothing is tracked, scored or saved, and History is not touched. The plot, the Lyrics and the playhead follow the song heard. Pause, Timeline clicks and the arrow keys work as during a Take; Space or the Listen button (it reads Stop listening meanwhile) ends it and the preview stays where the song stopped. Start while listening ends Listen first and begins the Take there, or at the Section's start when a Section is set (as any Start does). Only with Reference = Melody and a song chosen.
_Avoid_: practice mode, play-along, dry run

**Timing window**:
How early or late (up to ±100 ms) a Phrase may be sung and still be scored on pitch alone: each Phrase gets one timing shift, chosen with its Octave shift, and every moment of it is scored strictly at that shift.
_Avoid_: timing tolerance, slack

**Count-in**:
The between-Pass option where one bar of metronome clicks at the song's tempo (scaled by Speed) plays before the Section starts, in place of the Lead-in.
_Avoid_: pre-roll, click track

**In tune**:
In the green Band. "% in tune" is the share of sung time in green.

**Steadiness**:
The spread of pitch (SD in cents) across the stable middle of a held note, with attack and release left out.
_Avoid_: stability, precision

**Tracker**:
How the live dots find your pitch: Accurate (the neural network, SwiftF0, ~0.13 s behind the voice) or Fast (a classic pitch tracker, ~0.03 s, more dots in the wrong place). The saved score of a Take always comes from Accurate.
_Avoid_: pitch engine, detector mode
