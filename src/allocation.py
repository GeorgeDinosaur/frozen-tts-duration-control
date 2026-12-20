"""Exact discrete duration allocation and compression-response estimates."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, isfinite
from statistics import mean, median


class InfeasibleBudget(ValueError):
    """The requested budget cannot be constructed from the candidate frames."""


def window(natural, ratio, minimum_ratio):
    lower = tuple(max(1, ceil(Fraction(str(minimum_ratio)) * frames)) for frames in natural)
    budget = floor(Fraction(str(ratio)) * sum(natural) + Fraction(1, 2))
    if not lower or any(low > high for low, high in zip(lower, natural)):
        raise InfeasibleBudget("invalid natural frame counts or compression bounds")
    if not sum(lower) <= budget <= sum(natural):
        raise InfeasibleBudget("budget outside the compression bounds")
    return lower, budget


def allocate(costs, budget, anchor=None):
    """Minimize additive costs subject to exact integer frames and supplied domains."""
    if type(budget) is not int or budget < 1 or not costs:
        raise ValueError("expected a positive integer budget and at least one phrase")
    if any(not table for table in costs):
        raise InfeasibleBudget("an empty phrase candidate grid")
    if anchor is not None and len(anchor) != len(costs):
        raise ValueError("tie-break anchor must cover each phrase")
    candidates = []
    for table in costs:
        if any(type(frame) is not int or frame < 1 or not isfinite(value)
               for frame, value in table.items()):
            raise ValueError("candidate frames must be positive integers with finite costs")
        candidates.append(sorted(table.items()))

    remaining_min = [0] * (len(costs) + 1)
    remaining_max = remaining_min.copy()
    for i in reversed(range(len(costs))):
        remaining_min[i] = remaining_min[i + 1] + candidates[i][0][0]
        remaining_max[i] = remaining_max[i + 1] + candidates[i][-1][0]
    if not remaining_min[0] <= budget <= remaining_max[0]:
        raise InfeasibleBudget("budget outside the candidate bounds")

    values = {0: (0.0, 0)}
    parents = []
    for i, options in enumerate(candidates, start=1):
        next_values, previous = {}, {}
        low, high = budget - remaining_max[i], budget - remaining_min[i]
        for subtotal, (prefix_cost, prefix_distance) in sorted(values.items()):
            for frame, cost in options:
                total = subtotal + frame
                if total > high:
                    break
                distance = (frame - anchor[i - 1]) ** 2 if anchor is not None else 0
                value = (prefix_cost + cost, prefix_distance + distance)
                if total >= low and value < next_values.get(total, (float("inf"), 0)):
                    next_values[total] = value
                    previous[total] = frame
        values = next_values
        parents.append(previous)
    if budget not in values:
        raise InfeasibleBudget("candidate grid cannot realize the budget")

    frames = []
    subtotal = budget
    for previous in reversed(parents):
        frame = previous[subtotal]
        frames.append(frame)
        subtotal -= frame
    return tuple(reversed(frames))


def uniform(natural, lower, budget):
    """Bounded proportional allocation with the smallest squared rounding error."""
    ratio = budget / sum(natural)
    tables = [{n: (n - ratio * high) ** 2 / high for n in range(low, high + 1)}
              for low, high in zip(lower, natural)]
    return allocate(tables, budget)


def random_allocations(lower, upper, budget, count, rng):
    """Sample feasible allocations uniformly, using the completion count of each choice."""
    domains = [range(a, b + 1) for a, b in zip(lower, upper)]
    suffix = [{} for _ in range(len(domains) + 1)]
    suffix[-1] = {0: 1}
    for i in reversed(range(len(domains))):
        for remaining, ways in suffix[i + 1].items():
            for frames in domains[i]:
                total = remaining + frames
                if total <= budget:
                    suffix[i][total] = suffix[i].get(total, 0) + ways
    if not suffix[0].get(budget):
        raise InfeasibleBudget("random control has no feasible allocation")
    for _ in range(count):
        allocation = []
        remaining = budget
        for i, options in enumerate(domains):
            draw = rng.randrange(suffix[i][remaining])
            for frames in options:
                draw -= suffix[i + 1].get(remaining - frames, 0)
                if draw < 0:
                    allocation.append(frames)
                    remaining -= frames
                    break
        yield tuple(allocation)


def exchanges(center, lower, upper, delta):
    if len(center) != 2 or type(delta) is not int or delta < 1:
        raise ValueError("local exchange requires two phrases and a positive integer delta")
    left, right = center
    candidates = [(left + delta, right - delta), (left - delta, right + delta)]
    if not all(all(lo <= n <= hi for lo, n, hi in zip(lower, frames, upper))
               for frames in candidates):
        raise InfeasibleBudget("both local exchange directions must be feasible")
    return dict(zero=center, positive=candidates[0], negative=candidates[1])


def probe_frames(lower, natural, midpoint):
    mid = floor(Fraction(str(midpoint)) * natural + Fraction(1, 2))
    return tuple(sorted({lower, min(natural, max(lower, mid)), natural}))


@dataclass(frozen=True)
class SegmentSlope:
    short: int
    long: int
    errors_per_ms: float


def response_slopes(observations, frame_ms):
    """Each entry maps a probe frame count to paired edit counts over seeds."""
    frames = sorted(observations)
    return [
        SegmentSlope(a, b, (mean(observations[a]) - mean(observations[b])) / ((b - a) * frame_ms))
        for a, b in zip(frames, frames[1:])
    ]


def slope_bin(short, long, natural, midpoint):
    return "tight" if (short + long) / (2 * natural) < midpoint else "mild"


def fit_prior(samples, frame_ms, midpoint):
    groups = {"tight": [], "mild": []}
    for observations in samples:
        natural = max(observations)
        for segment in response_slopes(observations, frame_ms):
            group = slope_bin(segment.short, segment.long, natural, midpoint)
            groups[group].append(segment.errors_per_ms)
    return {group: median(values) for group, values in groups.items() if values}


def response_costs(observations, frame_ms, midpoint, prior=None, weight=0.0):
    if not observations or not 0 <= weight <= 1 or frame_ms <= 0:
        raise ValueError("invalid observations, frame duration or shrinkage weight")
    sizes = {len(counts) for counts in observations.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("all probe points must use the same number of paired seeds")
    natural = max(observations)
    cost = 0.0
    table = {natural: 0.0}
    for segment in reversed(response_slopes(observations, frame_ms)):
        group = slope_bin(segment.short, segment.long, natural, midpoint)
        slope = segment.errors_per_ms
        if prior and group in prior:
            slope = (1 - weight) * slope + weight * prior[group]
        for frames in range(segment.long - 1, segment.short - 1, -1):
            table[frames] = cost + (segment.long - frames) * frame_ms * slope
        cost = table[segment.short]
    return table


def heuristic_costs(natural, lower, char_counts, active_ratios, frame_ms, kind, speed_limit):
    if kind not in {"rate", "silence"}:
        raise ValueError("unknown heuristic")
    result = []
    for high, low, count, active in zip(natural, lower, char_counts, active_ratios):
        active = max(0.05, active)
        if kind == "rate":
            def cost(frames):
                rate = count / (frames * frame_ms / 1000 * active)
                return count * max(0.0, rate / speed_limit - 1.0) ** 2
        else:
            def cost(frames):
                fraction_removed = 1 - frames / high
                return high * max(0.0, fraction_removed - (1 - active)) ** 2
        result.append({n: cost(n) + 1e-6 * (high - n) ** 2 / high for n in range(low, high + 1)})
    return result


def shuffled_costs(tables, natural, permutation):
    """Transfer normalized-time response shapes while keeping recipient bounds."""
    result = []
    for i, source in enumerate(permutation):
        other = tables[source]
        low, high = min(other), max(other)
        result.append({
            n: other[min(high, max(low, round(n * natural[source] / natural[i])))]
            for n in tables[i]
        })
    return result
