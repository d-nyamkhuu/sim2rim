"""Gather state for contact-based footwork labels."""
from dataclasses import dataclass


@dataclass
class GatherTracker:
    """Contact history for the single held ball. Count a step on replant, once per shoe."""
    holder: int | None = None
    start: int = -1
    pivot: int = -1
    steps: int = 0
    contact: tuple = ()
    two_foot: bool = False

    def update(self, holder, contacts, sample):
        if holder != self.holder:
            self.two_foot = False
            self.holder, self.start, self.pivot, self.steps, self.contact = holder, (sample if holder is not None else -1), -1, 0, ()
        if holder is None:
            return
        if self.pivot < 0:
            self.pivot = next((i for i, grounded in enumerate(contacts) if grounded), -1)
            self.two_foot = len(contacts) == 2 and all(contacts)
        elif self.contact:
            # A simultaneous plant permits either pivot until one foot lifts.
            if self.two_foot and not all(contacts):
                if any(contacts):
                    self.pivot = int(contacts[1])
                self.two_foot = False
            self.steps += sum(now and not prev for now, prev in zip(contacts, self.contact))
        self.contact = tuple(contacts)
