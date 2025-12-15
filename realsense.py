import pyrealsense2 as rs
import numpy as np
from dora import Node
import pyarrow as pa

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
pipeline.start(config)

def main():
    node = Node()
    pa.array([])
    for event in node:
        if event["type"] == "INPUT" and event["id"] == "tick": 
            try:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
            except Exception as e:
                print(f"Failed to get frame: {e}")
                continue
            color_image = np.asanyarray(color_frame.get_data())
            node.send_output(
                "img", 
                pa.array(color_image.ravel()), 
                metadata={
                    "width": color_frame.get_width(),
                    "height": color_frame.get_height(),
                    "encoding": "bgr8"
                }
            )


if __name__ == "__main__":
    try:
        main()
    finally:
        pipeline.stop()
