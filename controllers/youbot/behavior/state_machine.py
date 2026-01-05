from enum import Enum, auto

class RobotState(Enum):
    SEARCH = auto()
    APPROACH = auto()
    PRE_GRAB = auto()
    GRAB = auto()
