# OpenMV N6 wireless YOLOv8 person detection with MJPEG streaming.
# Open http://<device-ip>:8080 from a browser on the same Wi-Fi network.

import csi
import ml
import network
import socket
import time
from ml.postprocessing.ultralytics import YoloV8


from wifi_config import WIFI_PROFILES
SSID, PASSWORD = WIFI_PROFILES["wireless_yolo_stream"]
PORT = 8080
JPEG_QUALITY = 25


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>OpenMV N6 YOLOv8 Stream</title>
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
    <h1>OpenMV N6 YOLOv8 Stream</h1>
    <img id="stream" src="/stream" alt="OpenMV stream">
    <p id="message">Live person detection</p>
    <script>
        const stream = document.getElementById('stream');
        const message = document.getElementById('message');

        stream.onload = function () {
            message.textContent = 'Live person detection';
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
        boxes = model.predict([img])

        person_count = 0
        max_confidence = 0.0

        for i, class_detections in enumerate(boxes):
            rects = []
            labels = []
            colors = []

            for rect, score in class_detections:
                person_count += 1
                if score > max_confidence:
                    max_confidence = score

                rects.append(rect)
                labels.append(
                    "{} {:.0f}%".format(model.labels[i], score * 100)
                )
                colors.append(model_class_colors[i])

            ml.utils.draw_predictions(
                img, rects, labels, colors, format=None
            )

        img.draw_string(
            (8, 8),
            "People:{}  FPS:{:.1f}".format(person_count, stream_fps),
            color=(255, 255, 0),
            scale=2,
        )
        img.draw_string(
            (8, 30),
            "Confidence:{:.0f}%".format(max_confidence * 100),
            color=(255, 255, 0),
            scale=2,
        )

        jpeg = img.to_jpeg(quality=JPEG_QUALITY, copy=True)
        header = (
            "\r\n--openmv\r\n"
            "Content-Type: image/jpeg\r\n"
            "Content-Length: {}\r\n\r\n"
        ).format(jpeg.size())

        client.sendall(header.encode())
        client.sendall(jpeg)

        stream_fps = clock.fps()
        frame_count += 1

        if frame_count % 30 == 0:
            print(
                "People:", person_count,
                "Confidence:", max_confidence,
                "Streaming FPS:", stream_fps,
                "JPEG bytes:", jpeg.size(),
            )


# Initialize the camera and model once. VGA keeps the source image large enough
# for detection while JPEG quality 25 limits Wi-Fi bandwidth.
csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.VGA)

model = ml.Model("/rom/yolov8n_192.tflite", postprocess=YoloV8(threshold=0.4))
print(model)

n = len(model.labels)
model_class_colors = [
    (int(255 * i // n), int(255 * (n - i - 1) // n), 255)
    for i in range(n)
]

wlan = connect_wifi()
ip_address = wlan.ipconfig("addr4")[0]
server = create_server()

print("Wi-Fi connected:", ip_address)
print("YOLOv8 stream: http://{}:{}".format(ip_address, PORT))

while True:
    if not wlan.isconnected():
        print("Wi-Fi connection lost")
        server.close()
        wlan = connect_wifi(wlan)
        ip_address = wlan.ipconfig("addr4")[0]
        server = create_server()
        print("Wi-Fi reconnected:", ip_address)
        print("YOLOv8 stream: http://{}:{}".format(ip_address, PORT))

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
