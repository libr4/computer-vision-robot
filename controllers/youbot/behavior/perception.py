class Perception:
    def __init__(self, camera, lidar):
        self.camera = camera
        self.lidar = lidar

    def visible_targets(self, ignored_ids):
        objects = self.camera.getRecognitionObjects()
        return [o for o in objects if o.getId() not in ignored_ids]

    def lidar_sectors(self):
        data = [min(x, 5.0) for x in self.lidar.getRangeImage()]
        return {
            "right": min(data[0:170]),
            "front": min(data[171:341]),
            "left": min(data[342:511]),
        }
