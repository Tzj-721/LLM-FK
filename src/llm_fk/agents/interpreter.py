from collections import defaultdict
from .parsing import domain
from ..scope import database_key


class Interpreter:
    def run(self, candidates, prompts, context):
        groups = defaultdict(list)
        for pair in candidates:
            key = database_key(pair.source.table) if prompts.prepared.scope == "same_database" else "all"
            groups[key].append(pair)
        knowledge = {key: context.ask("interpreter", prompts.interpreter(pairs), domain,
                         system=prompts.catalog["interpreter_system"]) for key, pairs in sorted(groups.items())}
        if len(groups) <= 1:
            knowledge = next(iter(knowledge.values()), "")
        context.stage("interpreter", {"domain_knowledge": knowledge})
        return knowledge
