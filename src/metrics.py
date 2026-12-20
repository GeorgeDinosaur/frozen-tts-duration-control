"""Transcription errors and paired, cross-cluster summaries."""
from collections import Counter, defaultdict
from math import isfinite
from random import Random
import unicodedata


def tokens(text, language):
    folded = unicodedata.normalize("NFKC", text).casefold()
    if language == "zh":
        return tuple(c for c in folded if unicodedata.category(c)[0] in "LMN")
    if language == "en":
        return tuple("".join(c if c.isalnum() or c == "'" else " " for c in folded).split())
    raise ValueError(f"unsupported scoring language: {language}")


def edits(reference, hypothesis, language):
    ref, hyp = tokens(reference, language), tokens(hypothesis, language)
    previous = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        current = [i]
        for j, actual in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1], len(ref)


def duration(samples, target, sample_rate, tolerance_ms):
    error = 1000 * (samples - target) / sample_rate
    return {"duration_error_ms": error, "within_tolerance": abs(error) <= tolerance_ms}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["ratio"], row["stage"], row["method"]].append(row)
    result = []
    for (split, ratio, stage, method), group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        failures = [r for r in group if r["status"] != "ok"]
        # Entire-reference deletions are the predeclared penalty for failed conditions.
        expected = sum(r["units"] for r in group)
        penalized = sum(r["errors"] for r in ok) + sum(r["units"] for r in failures)
        errors_ms = [abs(r["duration_error_ms"]) for r in ok if r.get("duration_error_ms") is not None]
        raw_errors = [abs(r["raw_duration_error_ms"]) for r in ok if r.get("raw_duration_error_ms") is not None]
        phrase_rates = [phrase["errors"] / phrase["units"] for r in ok
                        for phrase in r.get("phrases", []) if phrase["units"]]
        utterance_rates = sorted(r["errors"] / r["units"] for r in ok if r["units"])
        scored_speakers = [r["speaker_cosine"] for r in ok if "speaker_cosine" in r]
        result.append({
            "split": split, "ratio": ratio, "stage": stage, "method": method,
            "n": len(group), "failed": len(failures),
            "failure_reasons": dict(Counter(r["status"] for r in failures)),
            "cer_with_failure_penalty": penalized / expected if expected else None,
            "within_tolerance_fraction": (sum(bool(r.get("within_tolerance")) for r in ok) / len(group)
                                          if ratio is not None else None),
            "duration_mae_ms": sum(errors_ms) / len(errors_ms) if errors_ms else None,
            "raw_duration_mae_ms": sum(raw_errors) / len(raw_errors) if raw_errors else None,
            "mean_phrase_cer": sum(phrase_rates) / len(phrase_rates) if phrase_rates else None,
            "p90_utterance_cer": utterance_rates[int((len(utterance_rates) - 1) * .9)] if utterance_rates else None,
            "mean_speaker_cosine": sum(scored_speakers) / len(scored_speakers) if scored_speakers else None,
            "speaker_cosine_n": len(scored_speakers),
        })
    return result


def paired(rows, left, right, draws=1000, seed=991, successful_only=False):
    """Crossed text/speaker bootstrap for differences in micro-averaged edit rate."""
    matched = defaultdict(dict)
    for row in rows:
        if row["stage"] == "confirmation" and row["method"] in (left, right):
            key = row["text_id"], row["speaker_id"], row["ratio"]
            condition = row["method"], row["seed"]
            if condition in matched[key]:
                raise ValueError(f"duplicate condition {key} {condition}")
            matched[key][condition] = row
    observations = []
    for (text, speaker, _), pair in matched.items():
        seeds = {condition_seed for _, condition_seed in pair if condition_seed is not None} or {None}
        for condition_seed in sorted(seeds):
            a = pair.get((left, condition_seed), pair.get((left, None)))
            b = pair.get((right, condition_seed), pair.get((right, None)))
            if (a is None or b is None or
                    successful_only and (a["status"] != "ok" or b["status"] != "ok")):
                continue
            if a["units"] != b["units"]:
                raise ValueError("paired conditions must use the same reference")
            a_errors = a["errors"] if a["status"] == "ok" else a["units"]
            b_errors = b["errors"] if b["status"] == "ok" else b["units"]
            observations.append((text, speaker, a_errors - b_errors, a["units"]))
    if not observations:
        return None
    num, den = sum(o[2] for o in observations), sum(o[3] for o in observations)
    texts = sorted({o[0] for o in observations})
    speakers = sorted({o[1] for o in observations})
    rng = Random(seed)
    samples = []
    if len(texts) > 1 and len(speakers) > 1:
        for _ in range(draws):
            text_weights = Counter(rng.choices(texts, k=len(texts)))
            speaker_weights = Counter(rng.choices(speakers, k=len(speakers)))
            numerator = denominator = 0
            for text, speaker, difference, units in observations:
                weight = text_weights[text] * speaker_weights[speaker]
                numerator += weight * difference
                denominator += weight * units
            if denominator:
                samples.append(numerator / denominator)
    samples.sort()
    interval = ([samples[int((len(samples) - 1) * tail)] for tail in (0.025, 0.975)]
                if samples else None)
    return {"difference": num / den, "paired_n": len(observations), "ci95": interval,
            "text_clusters": len(texts), "speaker_clusters": len(speakers)}


def exchange_stability(rows):
    """Compare the signed positive-vs-negative effect before and after selection."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if (row["method"] in {"exchange_positive", "exchange_negative", "exchange_zero"}
                and row["stage"] in {"selection", "confirmation"} and row["status"] == "ok"):
            key = (row["text_id"], row["speaker_id"], row["ratio"])
            groups[key][row["stage"], row["seed"]][row["method"]] = row
    result = []
    for (text, speaker, ratio), group in sorted(groups.items()):
        changes = defaultdict(list)
        for (stage, seed), methods in sorted(group.items()):
            if len(methods) != 3:
                continue
            positive, negative, zero = (methods["exchange_" + name]
                                        for name in ("positive", "negative", "zero"))
            changes[stage].append({
                "seed": seed, "positive_minus_negative": positive["errors"] - negative["errors"],
                "positive_minus_zero": positive["errors"] - zero["errors"],
                "negative_minus_zero": negative["errors"] - zero["errors"],
            })
        if changes["selection"] and changes["confirmation"]:
            selection, confirmation = (
                sum(row["positive_minus_negative"] for row in changes[stage])
                for stage in ("selection", "confirmation")
            )
            result.append({"text_id": text, "speaker_id": speaker, "ratio": ratio, **changes,
                           "strict_direction_agrees": (selection * confirmation > 0
                                                       if selection and confirmation else None)})
    return result


def cosine(a, b):
    if len(a) != len(b) or not len(a):
        raise ValueError("embedding dimensions differ")
    energy = sum(x * x for x in a) * sum(y * y for y in b)
    if not isfinite(energy) or energy <= 0:
        raise ValueError("invalid embedding norm")
    return sum(x * y for x, y in zip(a, b)) / energy ** 0.5
