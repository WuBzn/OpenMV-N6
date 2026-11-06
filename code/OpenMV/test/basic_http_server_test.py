# OpenMV N6 basic HTTP server test.
# This verifies the Wi-Fi and browser connection before adding camera or AI.

import network
import socket
import time


from wifi_config import WIFI_PROFILES
SSID, PASSWORD = WIFI_PROFILES["basic_http_server_test"]
PORT = 8080


wlan = network.WLAN(network.WLAN.IF_STA)
wlan.active(True)

if not wlan.isconnected():
    print("Connecting to:", SSID)
    wlan.connect(SSID, PASSWORD)

    timeout = 20
    while not wlan.isconnected() and timeout > 0:
        print("Waiting for Wi-Fi...", timeout)
        time.sleep(1)
        timeout -= 1

if not wlan.isconnected():
    raise RuntimeError("Wi-Fi connection failed")

ip_address = wlan.ipconfig("addr4")[0]

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", PORT))
server.listen(2)

print("Wi-Fi connected:", ip_address)
print("Open: http://{}:{}".format(ip_address, PORT))

html = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>OpenMV N6</title>
</head>
<body>
    <h1>OpenMV N6 Wi-Fi Test</h1>
    <p>Wireless connection successful.</p>
    <p>Device IP: {}</p>
</body>
</html>
""".format(ip_address)

while True:
    client, address = server.accept()

    try:
        print("Browser connected:", address)
        client.recv(1024)

        body = html.encode()
        header = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=UTF-8\r\n"
            "Connection: close\r\n"
            "Content-Length: {}\r\n\r\n"
        ).format(len(body))

        client.sendall(header.encode())
        client.sendall(body)

    except OSError as error:
        print("Client error:", error)
    finally:
        client.close()
