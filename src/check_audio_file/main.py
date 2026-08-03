import argparse
import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import soundfile

from . import EXTENSIONS, __version__


def ensure_filetype(opt, path, filetype):
    if filetype == "file":
        othertype = "dir"
        check = "is_file"
    elif filetype == "dir":
        othertype = "file"
        check = "is_dir"
    if not getattr(path, check)():
        print(f"ERROR: `{opt}` requires {filetype.upper()} not {othertype.upper()}")
        sys.exit(1)

def is_clean(filepath):
    with soundfile.SoundFile(filepath) as sf:
        try:
            data = sf.read()
            # samplerate = sf.samplerate
        except soundfile.LibsndfileError:
            print("> File read error")
            return False
        # Check for skipped bytes; use a % loss threshold.
        loss_max_pct = 1
        if len(data) != sf.frames:
            loss_pct = abs(100 * ( 1 - len(data) / sf.frames))
            if loss_pct > loss_max_pct:
                print(f"> {len(data)} frames read out of {sf.frames} reported; {loss_pct}% lost")
                return False

    # # Check for out-of-bounds wave value.
    # threshold = 1.15
    # for i, pt in enumerate(data):
    #     if pt[0] > threshold or pt[1] > threshold:
    #         print(f"{i} ({round(i/samplerate, 1)}): {pt}")
    #         return False
    return True

def list_audio_files(base_dir):
    audio_files = []
    for ext in EXTENSIONS:
        audio_files.extend([f for f in base_dir.rglob(ext)])
    return sorted(audio_files)

def read_file(filepath):
    with soundfile.SoundFile(filepath) as sf:
        return sf.read()

def throws_error(filepath):
    with soundfile.SoundFile(filepath) as sf:
        sf.read()
        return sf._errorcode != 0

def show_dirty(paths):
    """Accepts a list of dirs or files."""
    files = []
    for p in paths:
        if p.is_file():
            files.append(p)
        else:
            files.extend(list_audio_files(p))
    dirty = []
    for p in sorted(files):
        print(f"Checking {p}")
        try:
            if not is_clean(p):
                dirty.append(p)
        except soundfile.LibsndfileError:
            dirty.append(p)

    # Report findings.
    print(f"\n{len(files):>8} audio files checked")
    print(f"{len(dirty):>8} bad files found")

    if dirty:
        print("\nBad files:")
    for fp in dirty:
        print(fp)

def show_info(base_dir):
    for fp in list_audio_files(base_dir):
        print(soundfile.info(fp))

def show_waveform(filepath, split=False):
    print(f"Loading {filepath}")
    y, sr = librosa.load(filepath, mono=False, sr=None)
    _, ax = plt.subplots()
    ax.set(title=filepath.name)
    print(f"Generating plot for: {filepath} (samplerate: {sr})")
    if split:
        y_harm, y_perc = librosa.effects.hpss(y)
        librosa.display.waveshow(y_harm, sr=sr, alpha=0.5, ax=ax, label="Harmonic")
        librosa.display.waveshow(y_perc, sr=sr, color='r', alpha=0.5, ax=ax, label="Percussive")
        ax.legend()
    else:
        librosa.display.waveshow(y, sr=sr)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--extensions", action="store_true", help="show valid file extensions")
    parser.add_argument("-i", "--info", action="store_true", help="show file metadata")
    parser.add_argument("-r", "--read", action="store_true", help="try simply reading the file")
    parser.add_argument("-w", "--waveform", action="store_true", help="show file waveform")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("PATH", type=Path, nargs="*", help="file(s) or directory(s)")
    args = parser.parse_args()

    if args.extensions:
        print(f"Valid extensions: {', '.join(EXTENSIONS)}")
        sys.exit()
    elif args.info:
        for f in args.PATH:
            ensure_filetype("--info", f, "file")
            show_info(f)
    elif args.read:
        for f in args.PATH:
            ensure_filetype("--read", f, "file")
            read_file(f)
    elif args.waveform:
        for f in args.PATH:
            ensure_filetype("--waveform", f, "file")
            show_waveform(f)
    else:
        show_dirty(args.PATH)



if __name__ == "__main__":
    main()
