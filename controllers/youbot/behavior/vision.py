from abc import ABC, abstractmethod


class Vision(ABC):
    @abstractmethod
    def perceive(self, image):
        """ Perform vision calculations and return the result """
        pass
    