import json
import threading

import paho.mqtt.client as mqtt


class Publisher:
    def __init__(self, broker, device_id="edge1"):
        self.topic = f"pose2sound/{device_id}"
        self.connected = threading.Event()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"pose2sound-{device_id}")
        self.client.will_set(f"{self.topic}/presence", "offline", qos=1, retain=True)
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.broker = broker

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print(f"MQTT connection failed: {reason_code}")
            return
        client.publish(f"{self.topic}/presence", "online", qos=1, retain=True)
        client.publish(f"{self.topic}/events", '{"type":"init"}', qos=0)
        self.connected.set()

    def on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected.clear()

    def start(self):
        self.client.connect(self.broker, 1883, keepalive=20)
        self.client.loop_start()
        if not self.connected.wait(8):
            self.client.disconnect()
            self.client.loop_stop()
            raise ConnectionError("MQTT broker unavailable")

    def event(self, kind, **values):
        self.client.publish(f"{self.topic}/events",
                            json.dumps({"type": kind, **values}), qos=0)

    def heartbeat(self, tracking, fps, processing_ms):
        self.client.publish(f"{self.topic}/status", json.dumps({
            "tracking": tracking,
            "fps": round(fps, 2) if fps is not None else None,
            "processing_ms": round(processing_ms, 2),
        }), qos=0)

    def close(self):
        if self.connected.is_set():
            result = self.client.publish(f"{self.topic}/presence", "offline",
                                         qos=1, retain=True)
            result.wait_for_publish(timeout=2)
        self.client.disconnect()
        self.client.loop_stop()
