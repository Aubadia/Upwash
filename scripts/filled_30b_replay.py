"""Deterministic replay treatments over the published packed batch order."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

TREATMENTS = ("t0", "t1", "t2", "t3", "t4")
SOURCE_STRIDE = 5


@dataclass(frozen=True)
class ReplayPlan:
    treatment: str
    steps: int
    warmup_steps: int
    decay_start: int
    replay_steps: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if self.steps < 10 or not 0 <= self.warmup_steps < self.decay_start < self.tail_start:
            raise ValueError("Replay requires at least ten updates and distinct stable, decay and tail boundaries")

        quota = self.steps // 10
        stable_steps = self.decay_start - self.warmup_steps
        if self.treatment == "t0":
            replay_steps = ()
        elif self.treatment == "t1":
            replay_steps = tuple(range(10, self.steps + 1, 10))
        elif self.treatment == "t2":
            replay_steps = tuple(self.warmup_steps + (j * stable_steps + quota - 1) // quota
                                 for j in range(1, quota + 1))
        elif self.treatment == "t3":
            replay_steps = tuple(self.decay_start + 1 + j * (self.steps - self.decay_start) // quota
                                 for j in range(quota))
        elif self.treatment == "t4":
            replay_steps = tuple(range(self.tail_start + 1, self.steps + 1))
        else:
            raise ValueError(f"Unknown replay treatment: {self.treatment}")

        if any(SOURCE_STRIDE * j > step - j for j, step in enumerate(replay_steps, 1)):
            raise ValueError("Replay source has not been seen before its scheduled repeat")
        object.__setattr__(self, "replay_steps", replay_steps)

    @property
    def tail_start(self):
        return self.steps - self.steps // 10

    @property
    def fork_step(self):
        return {"t3": self.decay_start, "t4": self.tail_start}.get(self.treatment)

    @property
    def milestones(self):
        return (self.decay_start, self.tail_start) if self.treatment == "t0" else ()

    def source_batch(self, step):
        prior_replays = bisect_left(self.replay_steps, step)
        if prior_replays < len(self.replay_steps) and self.replay_steps[prior_replays] == step:
            return SOURCE_STRIDE * (prior_replays + 1) - 1
        return step - prior_replays - 1

    def token_counts(self, step, tokens_per_step):
        replay_steps = bisect_right(self.replay_steps, step)
        return {
            "fresh_tokens": (step - replay_steps) * tokens_per_step,
            "replay_tokens": replay_steps * tokens_per_step,
        }

    def metadata(self, tokens_per_step):
        return {
            "treatment": self.treatment,
            "source_stride": SOURCE_STRIDE,
            "plan_version": 1,
            **self.token_counts(self.steps, tokens_per_step),
        }
