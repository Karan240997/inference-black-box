from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ShapeContract:
    batch_min: int = 2
    batch_max: int = 4
    sequence_min: int = 4
    sequence_max: int = 64
    eager_batch_max: int = 8
    eager_sequence_max: int = 96

    def __post_init__(self) -> None:
        if not all(type(value) is int for value in asdict(self).values()):
            raise ValueError("shape bounds must be integers")
        if not 2 <= self.batch_min < self.batch_max <= self.eager_batch_max:
            raise ValueError("invalid batch bounds")
        if not 2 <= self.sequence_min < self.sequence_max <= self.eager_sequence_max:
            raise ValueError("invalid sequence bounds")

    def decide(self, batch: int, sequence: int) -> str:
        if not (1 <= batch <= self.eager_batch_max and
                1 <= sequence <= self.eager_sequence_max):
            return "reject"
        if (self.batch_min <= batch <= self.batch_max and
                self.sequence_min <= sequence <= self.sequence_max):
            return "exported"
        return "eager"

    def verification_shapes(self) -> tuple[tuple[int, int], ...]:
        batch_mid = (self.batch_min + self.batch_max) // 2
        sequence_mid = (self.sequence_min + self.sequence_max) // 2
        return (
            (self.batch_min, self.sequence_min),
            (self.batch_min, self.sequence_max),
            (self.batch_max, self.sequence_min),
            (self.batch_max, self.sequence_max),
            (batch_mid, sequence_mid),
        )
