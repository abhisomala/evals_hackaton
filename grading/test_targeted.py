#!/usr/bin/env python3
"""Targeted placeholder checks: one case per Retention code path. Writes fixtures to
grading/placeholder/targeted/ (gitignored). Needs espeak-ng, Whisper, and SyncNet (the two
fits_original_duration cases go through score_lock for duration_match).

  python grading/test_targeted.py      # exit 0 only if every case behaves as expected
"""

import os
import sys
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score  # noqa: E402
from make_placeholders import SOURCE_VIDEO, SR, ffmpeg, speak  # noqa: E402

OUT = os.path.join(HERE, "placeholder", "targeted")
SCRIPT = "I'm on my way to the meeting"   # cremad_01
WRONG = "I wonder what this is about."    # the stale generation/lines.json line for cremad_01
DUR = 3.32


def wav(name, y):
    path = os.path.join(OUT, f"{name}.wav")
    sf.write(path, y, SR, subtype="PCM_16")
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    video = os.path.join(OUT, "clip.mp4")
    ffmpeg("-i", SOURCE_VIDEO, "-t", f"{DUR:.3f}", "-c:v", "libx264", "-c:a", "aac", video)

    base = wav("base", speak(SCRIPT, [], DUR))
    louder = wav("louder", speak(SCRIPT, ["louder"], DUR))
    quieter = wav("quieter", speak(SCRIPT, ["quieter"], DUR))
    higher = wav("higher", speak(SCRIPT, ["higher_pitch"], DUR))
    lower = wav("lower", speak(SCRIPT, ["lower_pitch"], DUR))
    long_take = wav("long", speak(SCRIPT, [], DUR + 0.6))
    wrong = wav("wrong_sentence", speak(WRONG, [], DUR))
    silent = wav("silent", np.zeros(int(DUR * SR), dtype=np.float32))

    def ret(path, n, retained, new, prior, **kw):
        return score.score_retention(path, n, retained, new, prior, **kw)

    def fits(path):
        dm = score.score_lock(path, video, DUR)["duration_match"]
        return ret(path, 2, [score.FITS_DURATION_TRAIT], [], [base], duration_match=dm), dm

    cases = []

    def case(name, fn, expect, check):
        try:
            r = fn()
            got, ok = check(r)
        except score.GradingError as e:
            got, ok = f"GradingError: {str(e)[:90]}", expect.startswith("raises")
        cases.append((name, expect, got, ok))

    case("round 1 baseline", lambda: ret(base, 1, [], ["lower_pitch"], []),
         "retention=1.0, notes flag baseline",
         lambda r: (f"retention={r['retention_score']} notes={r['notes'][0]!r}",
                    r["retention_score"] == 1.0 and "baseline" in r["notes"][0]))
    case("louder (new)", lambda: ret(louder, 2, [], ["louder"], [base]), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} rms {r['features']['rms_mean']:.4f}", r["new_trait"] == 1.0))
    case("quieter (new)", lambda: ret(quieter, 2, [], ["quieter"], [base]), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} rms {r['features']['rms_mean']:.4f}", r["new_trait"] == 1.0))
    case("higher_pitch (new)", lambda: ret(higher, 2, [], ["higher_pitch"], [base]), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} f0 {r['features']['f0_mean']:.1f}Hz", r["new_trait"] == 1.0))
    case("lower_pitch (new)", lambda: ret(lower, 2, [], ["lower_pitch"], [base]), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} f0 {r['features']['f0_mean']:.1f}Hz", r["new_trait"] == 1.0))
    case("louder retained, then dropped", lambda: ret(base, 3, ["louder"], [], [base, louder]),
         "retained_acoustic=0",
         lambda r: (f"retained_acoustic={r['retained_acoustic']}", r["retained_acoustic"] == 0.0))
    case("fits_original_duration pass", lambda: fits(base), "duration_fit=1 (<=0.25s)",
         lambda r: (f"duration_fit={r[0]['duration_fit']} off by {r[1]:.3f}s", r[0]["duration_fit"] == 1.0))
    case("fits_original_duration fail", lambda: fits(long_take), "duration_fit=0 (>0.25s)",
         lambda r: (f"duration_fit={r[0]['duration_fit']} off by {r[1]:.3f}s", r[0]["duration_fit"] == 0.0))
    case("same_words correct line", lambda: ret(base, 2, ["same_words"], [], [base], script=SCRIPT),
         "same_words>=0.8",
         lambda r: (f"same_words={r['same_words']:.3f} heard={r['transcript']!r}", r["same_words"] >= 0.8))
    case("same_words wrong line (B's bug)", lambda: ret(wrong, 2, ["same_words"], [], [base], script=SCRIPT),
         "same_words<=0.2",
         lambda r: (f"same_words={r['same_words']:.3f} heard={r['transcript']!r}", r["same_words"] <= 0.2))
    case("pause_after_way", lambda: ret(base, 2, ["pause_after_way"], [], [base]),
         "notes: 'pause_after_way: not scored, deferred'",
         lambda r: ("; ".join(r["notes"]), "pause_after_way: not scored, deferred" in r["notes"]))
    tags = ([score.SAME_WORDS_TRAIT, score.FITS_DURATION_TRAIT, "louder"], ["lower_pitch"])
    case("silent take vs flawed spoken take",
         lambda: (ret(silent, 2, *tags, [louder], script=SCRIPT, duration_match=0.0),
                  ret(base, 2, *tags, [louder], script=SCRIPT, duration_match=0.6)),
         "silent retention < spoken retention",
         lambda r: (f"silent={r[0]['retention_score']:.3f} spoken={r[1]['retention_score']:.3f}",
                    r[0]["retention_score"] < r[1]["retention_score"]))
    case("all-NaN retention", lambda: ret(base, 2, ["pause_after_way"], ["lower_pitch"], [silent]),
         "raises GradingError",
         lambda r: (f"returned retention={r['retention_score']}", False))

    width = max(len(c[0]) for c in cases)
    for name, expect, got, ok in cases:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  expect {expect}  |  got {got}")
    failed = sum(not c[3] for c in cases)
    print(f"{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
