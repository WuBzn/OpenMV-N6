# OpenMV N6 standalone Wi-Fi MJPEG streaming test.
# Open http://<device-ip>:8080 from a browser on the same Wi-Fi network.

import csi
import network
import socket
import time


from wifi_config import WIFI_PROFILES
SSID, PASSWORD = WIFI_PROFILES["wifi_mjpeg_test"]
PORT = 8080


def connect_wifi():
    wlan = network.WLAN(network.WLAN.IF_STA)
    wlan.active(True)

    print("Connecting to:", SSID)
    wlan.connect(SSID, PASSWORD)

    timeout = 20
    while not wlan.isconnected() and timeout > 0:
        print("Waiting for Wi-Fi...", timeout)
        time.sleep(1)
        timeout -= 1

    if not wlan.isconnected():
        raise RuntimeError("Wi-Fi connection failed")

    return wlan


# Use QVGA first to keep the initial bandwidth requirement low.
csi0 = csi.CSI()
csi0.reset()
csi0.framesize(csi.QVGA)
csi0.pixformat(csi.RGB565)

wlan = connect_wifi()
ip_address = wlan.ipconfig("addr4")[0]

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", PORT))
server.listen(2)

print("Wi-Fi connected:", ip_address)
print("MJPEG stream: http://{}:{}".format(ip_address, PORT))

clock = time.clock()

while True:
    print("Waiting for a browser...")
    client, address = server.accept()

    try:
        client.settimeout(5.0)
        print("Browser connected:", address)
        client.recv(1024)

        client.sendall(
            b"HTTP/1.1 200 OK\r\n"
            b"Server: OpenMV\r\n"
            b"Content-Type: multipart/x-mixed-replace; boundary=openmv\r\n"
            b"Cache-Control: no-cache\r\n"
            b"Pragma: no-cache\r\n\r\n"
        )

        frame_count = 0

        while True:
            clock.tick()
            frame = csi0.snapshot()
            jpeg = frame.to_jpeg(quality=35, copy=True)

            header = (
                "\r\n--openmv\r\n"
                "Content-Type: image/jpeg\r\n"
                "Content-Length: {}\r\n\r\n"
            ).format(jpeg.size())

            client.sendall(header.encode())
            client.sendall(jpeg)

            frame_count += 1
            if frame_count % 30 == 0:
                print("Streaming FPS:", clock.fps())

    except OSError as error:
        print("Stream disconnected:", error)
    finally:
        client.close()
