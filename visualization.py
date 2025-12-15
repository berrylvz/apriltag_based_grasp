import rerun as rr
from dora import Node
import pyarrow as pa

rr.init("visualization", spawn=True)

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
            # Convert BGR to RGB
            img = img[:, :, ::-1]
            rr.log("realsense/image", rr.Image(img))

if __name__ == "__main__":
    main()
