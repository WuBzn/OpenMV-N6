 # OpenMV N6 wireless person monitor
#
# The N6 runs YOLOv8 locally and exposes the latest detection result through
# a small HTTP server. Open http://<device-ip>:8080 from a computer connected
# to the same Wi-Fi network.

import csi
import ml
import network
import socket
import time
from ml.postprocessing.ultralytics import YoloV8


from wifi_config import WIFI_PROFILES
SSID, PASSWORD = WIFI_PROFILES["wireless_person_monitor"]
PORT = 8080


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>OpenMV N6 Person Monitor</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 32px; }
        .value { font-size: 2rem; font-weight: bold; }
        #state { color: #666; }
    </style>
</head>
<body>
    <h1>OpenMV N6 Person Monitor</h1>
    <p id="state">Connecting...</p>
    <p>Person count: <span class="value" id="count">-</span></p>
    <p>Highest confidence: <span id="confidence">-</span></p>
    <p>Inference speed: <span id="fps">-</span> FPS</p>
    <p>Device IP: <span id="ip">-</span></p>
    <script>
        async function updateStatus() {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 1500);

            try {
                const response = await fetch('/status', {
                    cache: 'no-store',
                    signal: controller.signal
                });
                const data = await response.json();
                document.getElementById('count').textContent = data.person_count;
                document.getElementById('confidence').textContent =
                    (data.max_confidence * 100).toFixed(1) + '%';
                document.getElementById('fps').textContent = data.fps.toFixed(1);
                document.getElementById('ip').textContent = data.ip;
                document.getElementById('state').textContent =
                    data.person_count > 0 ? 'Person detected' : 'No person detected';
            } catch (error) {
                document.getElementById('state').textContent = 'Connection lost';
            } finally {
                clearTimeout(timeoutId);
                setTimeout(updateStatus, 500);
            }
        }

        updateStatus();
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


def send_response(client, content_type, body):
    body_bytes = body.encode()
    header = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: {}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "Content-Length: {}\r\n"
        "\r\n"
    ).format(content_type, len(body_bytes))

    client.sendall(header.encode())
    client.sendall(body_bytes)


# Connect to Wi-Fi before loading the camera and model.
wlan = connect_wifi()
ip_address = wlan.ipconfig("addr4")[0]
print("Wi-Fi connected:", ip_address)

# Create a non-blocking HTTP server so inference continues while no browser is
# connected.
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", PORT))
server.listen(2)
server.setblocking(False)

print("Open: http://{}:{}".format(ip_address, PORT))

# Initialize the camera.
csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.RGB565)
csi0.framesize(csi.VGA)

# Load the YOLOv8 person detector from ROMFS.
model = ml.Model("/rom/yolov8n_192.tflite", postprocess=YoloV8(threshold=0.4))
print(model)

# Preserve the visualization used by the original OpenMV example.
n = len(model.labels)
model_class_colors = [
    (int(255 * i // n), int(255 * (n - i - 1) // n), 255)
    for i in range(n)
]

clock = time.clock()
frame_count = 0
person_count = 0
max_confidence = 0.0
current_fps = 0.0

while True:
    if not wlan.isconnected():
        print("Wi-Fi connection lost")
        wlan = connect_wifi(wlan)
        ip_address = wlan.ipconfig("addr4")[0]
        print("Wi-Fi reconnected:", ip_address)
        print("Open: http://{}:{}".format(ip_address, PORT))

    clock.tick()
    img = csi0.snapshot()

    # boxes contains one list per class. Each detection is ((x, y, w, h), score).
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
            labels.append(model.labels[i])
            colors.append(model_class_colors[i])

        ml.utils.draw_predictions(img, rects, labels, colors, format=None)

    current_fps = clock.fps()
    frame_count += 1

    # Accept at most one short HTTP request after each inference frame.
    client = None
    try:
        client, address = server.accept()
    except OSError:
        pass

    if client is not None:
        try:
            client.settimeout(0.25)
            request = client.recv(1024)

            if b"GET /status " in request:
                status = (
                    '{{"person_count":{},"max_confidence":{:.3f},'
                    '"fps":{:.1f},"ip":"{}"}}'
                ).format(
                    person_count,
                    max_confidence,
                    current_fps,
                    ip_address,
                )
                send_response(client, "application/json", status)
            else:
                send_response(client, "text/html; charset=UTF-8", HTML_PAGE)

        except OSError as error:
            # A browser may leave stale connections behind while Wi-Fi is
            # unavailable. A receive timeout is expected and can be ignored.
            if not error.args or error.args[0] != 110:
                print("HTTP client error:", error)
        finally:
            client.close()

    if frame_count % 30 == 0:
        print(
            "People:", person_count,
            "Confidence:", max_confidence,
            "FPS:", current_fps,
        )
