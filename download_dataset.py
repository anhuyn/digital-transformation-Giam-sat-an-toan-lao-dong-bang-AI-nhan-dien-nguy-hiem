from roboflow import Roboflow

rf = Roboflow(api_key="HBaDx6eBENHbLyYkXtvB")
project = rf.workspace("hi-6aoth").project("maybe_good_data_helpme-dyqxp")
dataset = project.version(1).download("yolov8")