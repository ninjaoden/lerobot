#!/usr/bin/env python

from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("nmini_leader")
@dataclass
class NMiniLeaderConfig(TeleoperatorConfig):
    """Configuration for the NMini leader teleoperator."""

    port: str
    disable_torque_on_disconnect: bool = True
    use_degrees: bool = True
    full_turn_motors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.full_turn_motors)) != len(self.full_turn_motors):
            raise ValueError("full_turn_motors contains duplicates.")
