"""Paired utterance comparisons with percentile bootstrap confidence intervals."""
from itertools import combinations

import numpy as np


def compare_models(models: list[dict], seed: int = 42, repeats: int = 2000) -> list[dict]:
    results = []
    for left, right in combinations(models, 2):
        a = {row["utt_id"]: row for row in left["utterances"]}
        b = {row["utt_id"]: row for row in right["utterances"]}
        paired = [(a[key], b[key]) for key in sorted(a.keys() & b.keys())]
        groups = {"overall": paired}
        for x, y in paired:
            groups.setdefault("bucket/" + x["bucket"], []).append((x, y))
        scores = {}
        rng = np.random.default_rng(seed)
        for group, rows in groups.items():
            metrics = {}
            for name, fields in {
                "cer_surface_micro": ("cer_edits", "cer_ref_len"),
                "cer_reading_micro": ("reading_edits", "reading_ref_len"),
                "wer_micro": ("wer_edits", "wer_ref_len"),
                "sim_centroid": ("sim_centroid",),
                "speaker_margin": ("speaker_margin",),
                "utmosv2": ("utmosv2",),
                "audiobox_pq": ("audiobox_pq",),
                "audiobox_ce": ("audiobox_ce",),
                "synth_sec": ("synth_sec",),
                "rtf": ("rtf",),
                "missing_rate": ("wav_found",),
            }.items():
                pairs = []
                for x, y in rows:
                    values = [r.get(field) for r in (x, y) for field in fields]
                    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in values):
                        continue
                    if len(fields) == 2 and (values[1] <= 0 or values[3] <= 0):
                        continue
                    pairs.append(values)
                if not pairs:
                    continue
                data = np.asarray(pairs, dtype=float)

                def delta(values):
                    if len(fields) == 2:
                        totals = values.sum(axis=-2)
                        return totals[..., 2] / totals[..., 3] - totals[..., 0] / totals[..., 1]
                    means = values.mean(axis=-2)
                    direction = -1 if name == "missing_rate" else 1
                    return direction * (means[..., 1] - means[..., 0])

                ci = None
                if len(data) > 1:
                    indices = rng.integers(len(data), size=(repeats, len(data)))
                    ci = np.quantile(delta(data[indices]), [0.025, 0.975]).tolist()
                metrics[name] = {"n_pairs": len(data), "delta_b_minus_a": float(delta(data)), "ci95": ci}
            scores[group] = {
                "expected_pairs": len(rows),
                "both_generated": sum(x["wav_found"] and y["wav_found"] for x, y in rows),
                "metrics": metrics,
            }
        results.append({"model_a": left["model"], "model_b": right["model"], "groups": scores})
    return results
