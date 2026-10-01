"""Column-level conflicts; shortest cycles in a graph with at most one outgoing edge."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from .parsing import choose


def multiple_references(pairs):
    groups = defaultdict(list)
    for pair in sorted(set(pairs)):
        groups[pair.source].append(pair)
    return [pairs for _, pairs in sorted(groups.items()) if len(pairs) > 1]


def shortest_cycle(pairs):
    outgoing = {}
    for pair in pairs:
        if pair.source in outgoing and outgoing[pair.source] != pair:
            raise ValueError("Resolve multiple references before cycle detection")
        outgoing[pair.source] = pair
    visited, cycles = set(), []
    for start in sorted(outgoing):
        path, position = [], {}
        node = start
        while node in outgoing and node not in visited:
            if node in position:
                cycle = path[position[node]:]
                first = min(range(len(cycle)), key=lambda i: cycle[i])
                cycles.append(cycle[first:] + cycle[:first])
                break
            position[node] = len(path)
            edge = outgoing[node]
            path.append(edge)
            node = edge.target
        visited.update(position)
    return min(cycles, key=lambda c: (len(c), c)) if cycles else []


class Verifier:
    def run(self, positives, domain, prompts, context):
        remaining = set(positives)
        removed = []
        def resolve(group):
            choices = {prompts.column_name(p.target): p for p in group}
            if len(choices) != len(group):
                raise ValueError("Ambiguous rendered candidate identifiers")
            return context.ask("verifier.multi", prompts.multi(group, domain),
                               lambda text: choose(text, "selected", choices), system=prompts.catalog["reasoning_system"])

        groups = multiple_references(remaining)
        # Each source-column group is independent. Wait for every decision before
        # updating the graph or starting the sequential cycle-removal phase.
        with ThreadPoolExecutor(max_workers=context.config.concurrency) as pool:
            decisions = list(pool.map(resolve, groups))
        for group, kept in zip(groups, decisions):
            removed.extend(p for p in group if p != kept)
            remaining.difference_update(p for p in group if p != kept)
        # Each successful cycle decision removes exactly one existing edge, so termination
        # is bounded by the number of positives without an arbitrary iteration cap.
        while cycle := shortest_cycle(remaining):
            choices = {prompts.edge_name(p): p for p in cycle}
            if len(choices) != len(cycle):
                raise ValueError("Ambiguous rendered cycle identifiers")
            deleted = context.ask("verifier.cycle", prompts.cycle(cycle, domain),
                                  lambda text: choose(text, "deleted", choices), system=prompts.catalog["reasoning_system"])
            remaining.remove(deleted)
            removed.append(deleted)
        result = sorted(remaining)
        context.stage("verifier", {"enabled": True, "status": "complete", "foreign_keys": [p.to_dict() for p in result],
                                   "removed": [p.to_dict() for p in removed]})
        return result
