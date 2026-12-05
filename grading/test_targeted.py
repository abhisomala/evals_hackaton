#!/usr/bin/env python3
"""Targeted placeholder checks: one case per Retention code path. Writes fixtures to
grading/placeholder/targeted/ (gitignored). Needs espeak-ng, Whisper, and SyncNet (the two
fits_original_duration cases go through score_lock for duration_match).

  python grading/test_targeted.py      # exit 0 only if every case behaves as expected
"""

import os
import sys
import tempfile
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
    long_take = wav("long", speak(SCRIPT, [], DUR + 0.6))  # tolerance at 3.32 s is 0.5 s
    wrong = wav("wrong_sentence", speak(WRONG, [], DUR))
    silent = wav("silent", np.zeros(int(DUR * SR), dtype=np.float32))

    def ret(path, n, retained, new, original, **kw):
        return score.score_retention(path, n, retained, new, original, **kw)

    def fits(path):
        dm = score.score_lock(path, video, DUR)["duration_match"]
        return ret(path, 2, [score.FITS_DURATION_TRAIT], [], base, duration_match=dm,
                   original_duration_sec=DUR), dm

    cases = []

    def case(name, fn, expect, check):
        try:
            r = fn()
            got, ok = check(r)
        except score.GradingError as e:
            got, ok = f"GradingError: {str(e)[:90]}", expect.startswith("raises")
        cases.append((name, expect, got, ok))

    case("round 1 is scored vs the original (no free 1.0)", lambda: ret(base, 1, [], ["lower_pitch"], base),
         "new_trait=0, retention<1",
         lambda r: (f"new_trait={r['new_trait']} retention={r['retention_score']:.3f}",
                    r["new_trait"] == 0.0 and r["retention_score"] < 1.0))
    case("round 1 lower_pitch vs original", lambda: ret(lower, 1, [], ["lower_pitch"], base),
         "new_trait=1", lambda r: (f"new_trait={r['new_trait']}", r["new_trait"] == 1.0))
    case("no original audio", lambda: ret(lower, 2, [], ["lower_pitch"], None),
         "raises GradingError", lambda r: (f"returned retention={r['retention_score']}", False))
    case("task_path", lambda: [score.task_path({"track": "director", "rounds": [{}]}),
                               score.task_path({"rounds": [{"note_style": "director"}]}),
                               score.task_path({"rounds": [{}]})],
         "['director', 'director', 'literal']",
         lambda r: (str(r), r == ["director", "director", "literal"]))
    case("louder (new)", lambda: ret(louder, 2, [], ["louder"], base), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} rms {r['features']['rms_mean']:.4f}", r["new_trait"] == 1.0))
    case("quieter (new)", lambda: ret(quieter, 2, [], ["quieter"], base), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} rms {r['features']['rms_mean']:.4f}", r["new_trait"] == 1.0))
    case("higher_pitch (new)", lambda: ret(higher, 2, [], ["higher_pitch"], base), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} f0 {r['features']['f0_mean']:.1f}Hz", r["new_trait"] == 1.0))
    case("lower_pitch (new)", lambda: ret(lower, 2, [], ["lower_pitch"], base), "new_trait=1",
         lambda r: (f"new_trait={r['new_trait']} f0 {r['features']['f0_mean']:.1f}Hz", r["new_trait"] == 1.0))
    case("louder retained, then dropped below the original", lambda: ret(quieter, 3, ["louder"], [], base),
         "retained_acoustic=0",
         lambda r: (f"retained_acoustic={r['retained_acoustic']}", r["retained_acoustic"] == 0.0))
    case("fits_original_duration pass", lambda: fits(base), "duration_fit=1 (<=0.5s)",
         lambda r: (f"duration_fit={r[0]['duration_fit']} off by {r[1]:.3f}s", r[0]["duration_fit"] == 1.0))
    case("fits_original_duration fail", lambda: fits(long_take), "duration_fit=0 (>0.5s)",
         lambda r: (f"duration_fit={r[0]['duration_fit']} off by {r[1]:.3f}s", r[0]["duration_fit"] == 0.0))
    case("same_words correct line", lambda: ret(base, 2, ["same_words"], [], base, script=SCRIPT),
         "same_words>=0.8",
         lambda r: (f"same_words={r['same_words']:.3f} heard={r['transcript']!r}", r["same_words"] >= 0.8))
    case("same_words wrong line (B's bug)", lambda: ret(wrong, 2, ["same_words"], [], base, script=SCRIPT),
         "same_words<=0.2",
         lambda r: (f"same_words={r['same_words']:.3f} heard={r['transcript']!r}", r["same_words"] <= 0.2))
    y = score._load(base)
    way_end = next(w[2] for w in score._transcription(base)[1] if score._bare(w[0]) == "way")
    cut = int(way_end * score.SR)
    paused = wav("paused", np.concatenate([y[:cut], np.zeros(int(0.5 * score.SR), np.float32), y[cut:]]))
    case("pause_after_way (new) with a 0.5 s pause",
         lambda: ret(paused, 2, [], ["pause_after_way"], base),
         "new_trait=1, pause ~0.5s",
         lambda r: (f"new_trait={r['new_trait']} | {r['notes'][0]}", r["new_trait"] == 1.0))
    case("pause_after_way (new) without a pause",
         lambda: ret(base, 2, [], ["pause_after_way"], base),
         "new_trait=0",
         lambda r: (f"new_trait={r['new_trait']} | {r['notes'][0]}", r["new_trait"] == 0.0))
    case("pause_after_way retained, then dropped",
         lambda: (ret(paused, 3, ["pause_after_way"], [], base),
                  ret(base, 3, ["pause_after_way"], [], base)),
         "retained_acoustic 1 (kept) and 0 (dropped)",
         lambda r: (f"kept={r[0]['retained_acoustic']} dropped={r[1]['retained_acoustic']}",
                    r[0]["retained_acoustic"] == 1.0 and r[1]["retained_acoustic"] == 0.0))
    case("pause_after_<word> when the word is not spoken",
         lambda: ret(base, 2, [], ["pause_after_banana", "louder"], base),
         "new_trait=0 (pause fails, louder fails)",
         lambda r: (f"new_trait={r['new_trait']} | {r['notes'][0]}", r["new_trait"] == 0.0))
    case("directability_score",
         lambda: [score.directability(0.6, c) for c in (0.5, score.LOCK_LSE_C_FLOOR, 2.9275, 9.0)],
         "[0.3, 0.3, 0.55, 0.8] (lock_norm 0, 0, 0.5, 1)",
         lambda r: (str([round(x, 3) for x in r]), [round(x, 3) for x in r] == [0.3, 0.3, 0.55, 0.8]))
    case("lock offset penalty",
         lambda: [score.lock_norm(9.0, o) for o in (0, 3, -6, 15, -20)],
         "[1.0, 0.8, 0.6, 0.0, 0.0] (linear to 0 at 15 frames)",
         lambda r: (str([round(x, 3) for x in r]), [round(x, 3) for x in r] == [1.0, 0.8, 0.6, 0.0, 0.0]))
    tags = ([score.SAME_WORDS_TRAIT, score.FITS_DURATION_TRAIT, "louder"], ["lower_pitch"])
    case("silent take vs flawed spoken take",
         lambda: (ret(silent, 2, *tags, base, script=SCRIPT, duration_match=0.0,
                      original_duration_sec=DUR),
                  ret(base, 2, *tags, base, script=SCRIPT, duration_match=0.6,
                      original_duration_sec=DUR)),
         "silent retention < spoken retention",
         lambda r: (f"silent={r[0]['retention_score']:.3f} spoken={r[1]['retention_score']:.3f}",
                    r[0]["retention_score"] < r[1]["retention_score"]))
    case("all-NaN retention", lambda: ret(base, 2, ["smiling"], ["lower_pitch"], silent),
         "raises GradingError",
         lambda r: (f"returned retention={r['retention_score']}", False))

    def fit_at(dm, orig):
        return ret(base, 2, [score.FITS_DURATION_TRAIT], [], base, duration_match=dm,
                   original_duration_sec=orig)["duration_fit"]

    case("duration tolerance = max(0.5s, 15%)",
         lambda: [fit_at(0.45, 2.0), fit_at(0.55, 2.0), fit_at(0.55, 4.0), fit_at(0.65, 4.0)],
         "[1, 0, 1, 0] (2 s clip: 0.5 s; 4 s clip: 0.6 s)",
         lambda r: (str([int(x) for x in r]), r == [1.0, 0.0, 1.0, 0.0]))
    wer = score.word_error_rate
    case("contractions are not word errors",
         lambda: [wer("I'm on my way to the meeting", "I am on my way to the meeting."),
                  wer("We'll stop in a couple of minutes", "We will stop in a couple of minutes"),
                  wer("I think I have a doctor's appointment", "I think I have a doctors appointment"),
                  wer("We'll stop in a couple of minutes", "will stop in a couple of minutes"),
                  wer("I do not know", "I don\u2019t know")],
         "wer [0, 0, 0, >0, 0] (dropped 'We' still counts)",
         lambda r: (str([round(x, 3) for x in r]),
                    r[0] == r[1] == r[2] == r[4] == 0.0 and r[3] > 0))

    def summary():
        det = [{"model_id": m, "path": path, "round": n, "retention_score": v,
                "lse_d": 10.0 + n, "lse_c": 3.0, "directability": v / 2, "duration_match": 0.2,
                "same_words": 1.0, "duration_fit": 1.0}
               for m, v in (("model_b", 0.4), ("model_a", 0.8)) for n in (1, 2, 3)
               for path in ("literal", "director")]
        with tempfile.TemporaryDirectory() as d:
            return score.write_summary(det, os.path.join(d, "summary.csv"))

    case("summary groups by model x path",
         summary, "24 rows: model_a literal/director/all x 1,2,3,all then model_b; round 1 included",
         lambda r: (f"{[(x['model_id'], x['path'], x['retention_score']) for x in r if x['round'] == 'all']} rows={len(r)}",
                    [(x["model_id"], x["path"], x["round"]) for x in r] ==
                    [(m, p, n) for m in ("model_a", "model_b") for p in ("literal", "director", "all")
                     for n in ("1", "2", "3", "all")]
                    and [x["retention_score"] for x in r if x["round"] == "all"] == ["0.8000"] * 3 + ["0.4000"] * 3
                    and [x["directability_score"] for x in r if x["round"] == "all"] == ["0.4000"] * 3 + ["0.2000"] * 3
                    and all(x["n_rows"] == {("all", "all"): 6, ("all", "x"): 2}.get(
                        (x["path"], "all" if x["round"] == "all" else "x"),
                        3 if x["round"] == "all" else 1) for x in r)))

    width = max(len(c[0]) for c in cases)
    for name, expect, got, ok in cases:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  expect {expect}  |  got {got}")
    failed = sum(not c[3] for c in cases)
    print(f"{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
