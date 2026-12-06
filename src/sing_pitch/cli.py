"""Command line: `sing-pitch import <audio file | YouTube link | folder of Logic stems>`, `sing-pitch lyrics <song>`
and `sing-pitch calibrate`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from .library import Importer, Library, SongImportError


def build_importer(model: str, progress: Callable[[str], None]) -> Importer:
    from .library import adapters
    from .library.tempo import detect_tempo

    adapters.require_ffmpeg()
    models = config.models_dir()
    return Importer(Library(config.data_dir()), adapters.AudioSeparatorSeparator(models, model),
                    adapters.RmvpeExtractor(models), adapters.YtDlpDownloader(), progress=progress, tempo=detect_tempo)


def import_main(argv: list[str], make_importer: Callable[[], Importer] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sing-pitch import",
                                description="Import a song: audio file, YouTube link, or folder of Logic stems.")
    p.add_argument("source")
    p.add_argument("--force", action="store_true", help="import again even if the song is already in the library")
    p.add_argument("--model", default=config.DEFAULT_SEPARATOR_MODEL, help="audio-separator vocal model file name")
    args = p.parse_args(argv)

    def say(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    try:
        importer = make_importer() if make_importer else build_importer(args.model, say)
        src = args.source
        if src.startswith(("http://", "https://")):
            song = importer.import_url(src, force=args.force)
        elif Path(src).is_dir():
            song = importer.import_stems(Path(src), force=args.force)
        else:
            song = importer.import_file(Path(src), force=args.force)
    except SongImportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    line = song.load_reference()
    voiced = float(np.mean(line.confidence >= 0.3)) if line.confidence.size else 0.0
    print(f"{song.id}: {song.meta.title}  ({song.meta.stems_from} stems, {voiced:.0%} of frames voiced)")
    print(f"  listen: {song.vocals_path}\n          {song.backing_path}")
    return 0


def calibrate_main(argv: list[str], make_run=None, output_name: str | None = None, home: Path | None = None,
                   wait: Callable[[float], None] | None = None) -> int:
    """Clicks in the headphones; clap or sing "ta" on each. Stores the delay for the current output device."""
    import time

    from .calibration import CalibrationRun
    from .settings import DEFAULT_OUTPUT, Settings

    argparse.ArgumentParser(prog="sing-pitch calibrate",
                            description="Measure the headphone-to-mic latency used by Melody Takes.").parse_args(argv)
    if make_run is None:
        from .audio_input import SoundDeviceInput, list_inputs, pick_input
        from .playback.outputs import default_output_name

        output_name = default_output_name()
        make_run = lambda: CalibrationRun(SoundDeviceInput(pick_input(list_inputs())))   # noqa: E731
    output = output_name or DEFAULT_OUTPUT
    print(f"Output: {output}. In 1.5 s, 8 clicks: clap or sing 'ta' exactly on each one.", flush=True)
    run = make_run()
    run.start()
    (wait or time.sleep)(run.duration_s + 0.3)
    result = run.finish()
    if result.latency_s is None:
        print(f"error: heard {result.matched} of 8 answers. Try again, louder, closer to the mic.", file=sys.stderr)
        return 1
    settings = Settings.load(home or config.data_dir())
    settings.set_latency(output, result.latency_s, on_clocks=result.on_clocks)
    settings.save()
    print(f"{output}: {1000 * result.latency_s:.0f} ms ({result.matched}/8 answers, spread "
          f"{1000 * result.spread_s:.0f} ms). Saved as the default for Melody Takes.")
    return 0


VERDICTS = {"ok": "the lyrics match this version",
            "check": "some lines are skipped or doubtful: check them while you sing",
            "mismatch": "most lines do not match: the lyrics are probably of another version, or another song"}


def lyrics_main(argv: list[str], make_aligner=None, fetch=None, home: Path | None = None) -> int:
    """Add a song's Lyrics: from LRCLIB, or from a text file (pasted lyrics or an LRC file), placed on its vocal."""
    from .lyrics import lrclib, store
    from .lyrics.build import build
    from .lyrics.text import lines_of

    p = argparse.ArgumentParser(prog="sing-pitch lyrics",
                                description="Add the lyrics of an imported song, timed to its vocal.")
    p.add_argument("song", help="the song's id or part of its title")
    p.add_argument("--file", type=Path, help="a text file with the lyrics (one line per line, or an LRC file)")
    p.add_argument("--force", action="store_true", help="redo them even if the song already has lyrics")
    args = p.parse_args(argv)

    library = Library(home or config.data_dir())
    try:
        song = _find_song(library, args.song)
    except LookupError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if store.load(song.dir) is not None and not args.force:
        print(f"{song.meta.title} already has lyrics (--force to redo them)")
        return 0
    if args.file is not None:
        lines = lines_of(args.file.read_text(encoding="utf-8"))
        source, ref = "file", {"name": args.file.name}
    else:
        try:
            found = lrclib.find(song.meta.title, song.meta.duration_s, fetch=fetch)
        except lrclib.LyricsNotFound as e:
            print(f"error: {e}. Paste the lyrics into a text file and add them with --file.", file=sys.stderr)
            return 1
        lines = found.lines
        source, ref = "lrclib", {"id": found.lrclib_id, "artist": found.artist, "track": found.track}
        print(f"LRCLIB: {found.artist} - {found.track}", file=sys.stderr)
    if not lines:
        print("error: no lyrics in the text", file=sys.stderr)
        return 1
    if make_aligner is None:
        from .lyrics.aligner import MmsAligner

        make_aligner = lambda: MmsAligner(config.models_dir())   # noqa: E731
    aligner = make_aligner()
    print(f"Placing {len(lines)} lines on the vocal (about a third of the song's length)...", file=sys.stderr,
          flush=True)
    lyrics = build(lines, aligner.logp(song.vocals_path), aligner.vocab, source=source, source_ref=ref,
                   aligner=aligner.name, blank=aligner.blank)
    store.save(song.dir, lyrics)
    placed = [ln for ln in lyrics.lines if not ln.skipped]
    print(f"{song.meta.title}: {len(placed)} of {len(lyrics.lines)} lines placed, {VERDICTS[lyrics.verdict]}.")
    for ln in lyrics.lines:
        if ln.skipped:
            print(f"  not sung in this version: {ln.text}")
        elif ln.doubtful:
            print(f"  doubtful at {ln.start_s:6.1f} s: {ln.text}")
    return 0


def _find_song(library: Library, query: str):
    try:
        return library.get(query)
    except KeyError:
        pass
    q = query.lower()
    hits = [s for s in library.list_songs() if q in s.meta.title.lower() or q in s.id]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise LookupError(f"no song matches {query!r}")
    raise LookupError(f"{len(hits)} songs match {query!r}: " + "; ".join(s.id for s in hits))
