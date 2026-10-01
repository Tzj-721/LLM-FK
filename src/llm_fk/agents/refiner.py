from concurrent.futures import ThreadPoolExecutor
from .parsing import binary


class Refiner:
    def run(self, candidates, domain, prompts, context):
        def judge(pair):
            return context.ask("refiner", prompts.refiner(pair, domain), binary,
                               system=prompts.catalog["reasoning_system"])
        with ThreadPoolExecutor(max_workers=context.config.concurrency) as pool:
            decisions = list(pool.map(judge, candidates))
        positives = [pair for pair, accepted in zip(candidates, decisions) if accepted]
        context.stage("refiner", {"decisions": [{"pair": pair.to_dict(), "accepted": accepted}
                                                for pair, accepted in zip(candidates, decisions)]})
        return positives
