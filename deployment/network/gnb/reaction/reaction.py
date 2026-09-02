#!/usr/bin/env python3

import json
import zmq
import subprocess
import time

# ZMQ config
PUB_IP = "10.100.0.9"
PORT = 5556
context = zmq.Context()
subscriber = context.socket(zmq.SUB)
subscriber.connect(f"tcp://{PUB_IP}:{PORT}")

# Subscribe to all messages
subscriber.setsockopt_string(zmq.SUBSCRIBE, "")

handover_in_progress = False

print(f"Connected to tcp://{PUB_IP}:{PORT}")
print("Waiting for messages...")

while True:
    try:
        message = subscriber.recv_string()
        data = json.loads(message)

        handover = data.get("handover", False)
        jamming_percent = data.get("severity", 0.0)

        print(
            f"Handover={handover} | "
            f"Jamming Percentage={jamming_percent}"
        )

        if (
            handover is True
            and jamming_percent > 0.5
            and not handover_in_progress
        ):
            print(
                f"Jamming detected "
                f"(severity={jamming_percent}). "
                f"Executing handover..."
            )

            handover_in_progress = True

            try:
                result = subprocess.run(
                    ["/gnb/do_handover.sh"],
                    check=True,
                    text=True,
                    capture_output=True
                )

                print("Handover completed")
                print(result.stdout)
                time.sleep(5)

            except subprocess.CalledProcessError as e:
                print(f"Handover failed: {e}")
                print(e.stderr)

            finally:
                handover_in_progress = False

    except json.JSONDecodeError:
        print(f"Invalid JSON received: {message}")

    except KeyboardInterrupt:
        print("Stopping subscriber...")
        break

    except Exception as e:
        print(f"Error: {e}")