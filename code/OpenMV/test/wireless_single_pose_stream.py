# OpenMV N6 wireless MoveNet single-pose detection with MJPEG streaming.
# Open http://<device-ip>:8080 from a browser on the same Wi-Fi network.

import csi
import ml
import network
import socket
import time
from ml.postprocessing.mediapipe import MoveNet


from wifi_config import WIFI_PROFILES
SSID, PASSWORD = WIFI_PROFILES["wireless_single_pose_stream"]
PORT = 8080
JPEG_QUALITY = 20
POSE_THRESHOLD = 0.4


# COCO keypoint connections used to draw the detected body skeleton.
BODY_LINES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 5),
    (0, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>OpenMV N6 Single Pose Stream</title>
    <style>
        body {
            margin: 0;
            padding: 24px;
            background: #111;
            color: white;
            font-family: Arial, sans-serif;
            text-align: center;
        }
        h1 { margin: 0 0 18px; }
        #stream {
            width: min(95vw, 960px);
            height: auto;
            border: 2px solid #555;
            background: black;
        }
        #message { color: #bbb; }
    </style>
</head>
<body>
    <h1>OpenMV N6 Single Pose Stream</h1>
    <img id="stream" src="/stream" alt="OpenMV stream">
    <p id="message">Live single-pose detection</p>
    <script>
        const stream = document.getElementById('stream');
        const message = document.getElementById('message');

        stream.onload = function () {
            message.textContent = 'Live single-pose detection';
        };

        stream.onerror = function () {
            message.textContent = 'Stream disconnected. Reconnecting...';
            setTimeout(function () {
                stream.src = '/stream?t=' + Date.now();
            }, 1500);
        };
    </script>
</body>
</html>
"""


def filter_keypoints(keypoints, threshold=POSE_THRESHOLD):
    """Remove uncertain keypoints and lines connected to them."""
    valid = {i for i, keypoint in enumerate(keypoints) if keypoint[2] > threshold}
    remap = {old: new for new, old in enumerate(sorted(valid))}
    filtered_keypoints = [
        keypoint for i, keypoint in enumerate(keypoints) if i in valid
    ]
    filtered_body_lines = [
        (remap[a], remap[b])
        for a, b in BODY_LINES
        if a in valid and b in valid
    ]
    return filtered_keypoints, filtered_body_lines


def connect_wifi(wlan=None):
    if wlan is None:
        wlan = network.WLAN(network.WLAN.IF_STA)

    wlan.active(True)

    while not wlan.isconnected():
        print("Connecting to:", SSID)

        try:
            wlan.disconnect()
        except OSError:
            pass

        time.sleep_ms(200)

        try:
            wlan.connect(SSID, PASSWORD)
        except OSError as error:
            print("Wi-Fi connect error:", error)

        timeout = 20
        while not wlan.isconnected() and timeout > 0:
            print("Waiting for Wi-Fi...", timeout)
            time.sleep(1)
            timeout -= 1

        if not wlan.isconnected():
            print("Wi-Fi unavailable. Retrying in 5 seconds...")
            time.sleep(5)

    return wlan


def create_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(2)
    server.settimeout(1.0)
    return server


def send_page(client):
    body = HTML_PAGE.encode()
    header = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/html; charset=UTF-8\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "Content-Length: {}\r\n\r\n"
    ).format(len(body))

    client.sendall(header.encode())
    client.sendall(body)


def stream_video(client, wlan):
    client.sendall(
        b"HTTP/1.1 200 OK\r\n"
        b"Server: OpenMV\r\n"
        b"Content-Type: multipart/x-mixed-replace; boundary=openmv\r\n"
        b"Cache-Control: no-cache\r\n"
        b"Pragma: no-cache\r\n\r\n"
    )

    clock = time.clock()
    stream_fps = 0.0
    frame_count = 0

    while wlan.isconnected():
        clock.tick()
        img = csi0.snapshot()

        # joints is a list containing at most one
        # ((x, y, w, h), score, keypoints) tuple.
        inference_start = time.ticks_us()
        joints = model.predict([img])
        inference_ms = time.ticks_diff(time.ticks_us(), inference_start) / 1000.0
        pose_score = 0.0
        visible_keypoints = 0

        for rect, score, keypoints in joints:
            pose_score = score
            filtered_keypoints, filtered_body_lines = filter_keypoints(keypoints)
            visible_keypoints = len(filtered_keypoints)

            ml.utils.draw_predictions(
                img,
                [rect],
                ("person {:.0f}%".format(score * 100),),
                ((0, 0, 255),),
                format=None,
            )
            ml.utils.draw_skeleton(
                img,
                filtered_keypoints,
                filtered_body_lines,
                kp_color=(255, 0, 0),
                line_color=(0, 255, 0),
            )

        img.draw_string(
            (8, 8),
            "Pose:{}  FPS:{:.1f}".format("Yes" if joints else "No", stream_fps),
            color=(255, 255, 0),
            scale=2,
        )
        img.draw_string(
            (8, 30),
            "Confidence:{:.0f}%  Points:{}".format(
                pose_score * 100, visible_keypoints
            ),
            color=(255, 255, 0),
            scale=2,
        )
        img.draw_string(
            (8, 52),
            "Inference:{:.1f}ms".format(inference_ms),
            color=(255, 255, 0),
            scale=2,
        )

        jpeg_start = time.ticks_us()
        jpeg = img.to_jpeg(quality=JPEG_QUALITY, copy=True)
        jpeg_ms = time.ticks_diff(time.ticks_us(), jpeg_start) / 1000.0
        header = (
            "\r\n--openmv\r\n"
            "Content-Type: image/jpeg\r\n"
            "Content-Length: {}\r\n\r\n"
        ).format(jpeg.size())

        send_start = time.ticks_us()
        client.sendall(header.encode())
        client.sendall(jpeg)
        send_ms = time.ticks_diff(time.ticks_us(), send_start) / 1000.0

        stream_fps = clock.fps()
        frame_count += 1

        if frame_count % 30 == 0:
            print(
                "Pose:", bool(joints),
                "Confidence:", pose_score,
                "Keypoints:", visible_keypoints,
                "Inference ms:", inference_ms,
                "JPEG ms:", jpeg_ms,
                "Send ms:", send_ms,
                "Streaming FPS:", stream_fps,
                "JPEG bytes:", jpeg.size(),
            )


# Initialize the camera and model once. MoveNet consumes a 192x192 tensor, so
# QVGA keeps enough source detail while reducing JPEG and Wi-Fi work.
csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.QVGA)

model = ml.Model(
    "/rom/movenet_singlepose_192.tflite",
    postprocess=MoveNet(threshold=POSE_THRESHOLD),
)
print(model)

wlan = connect_wifi()
ip_address = wlan.ipconfig("addr4")[0]
server = create_server()

print("Wi-Fi connected:", ip_address)
print("Single-pose stream: http://{}:{}".format(ip_address, PORT))

while True:
    if not wlan.isconnected():
        print("Wi-Fi connection lost")
        server.close()
        wlan = connect_wifi(wlan)
        ip_address = wlan.ipconfig("addr4")[0]
        server = create_server()
        print("Wi-Fi reconnected:", ip_address)
        print("Single-pose stream: http://{}:{}".format(ip_address, PORT))

    client = None

    try:
        client, address = server.accept()
    except OSError:
        continue

    try:
        client.settimeout(5.0)
        request = client.recv(1024)
        print("Browser request:", address)

        if b"GET /stream" in request:
            stream_video(client, wlan)
        else:
            send_page(client)

    except OSError as error:
        print("Browser disconnected:", error)
    finally:
        if client is not None:
            client.close()
