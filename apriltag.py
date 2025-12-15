from pupil_apriltags import Detector
import cv2
from dora import Node
import pyarrow as pa

detector = Detector(
    families="tag36h11",
    nthreads=4,
    quad_decimate=2.0,
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25,
    debug=0,
)

def main():
    node = Node()
    pa.array([])

    for event in node:
        if event["type"] == "INPUT" and event["id"] == "img":
            img = event["value"].to_numpy()
            metadata = event["metadata"]
            width = metadata.get("width", 640)
            height = metadata.get("height", 480)
            img = img.reshape((height, width, 3))
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            tags = detector.detect(gray_img, 
                                   estimate_tag_pose=True, 
                                   camera_params=[604.9804077148438, 604.8917236328125, 310.1200866699219, 235.96502685546875], 
                                   tag_size=0.032)
            if len(tags) != 0:
                # result includes Rotation matrix and translation vector
                result = {
                    "pose_R": tags[0].pose_R.flatten().tolist(),
                    "pose_t": tags[0].pose_t.flatten().tolist(),
                }
                node.send_output("tag", pa.array([result]))


if __name__ == "__main__":
    main()
