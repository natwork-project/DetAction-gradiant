#!/usr/bin/env python3

import json
import os
import zmq
import subprocess
import time

# ZMQ config
PUB_IP = "10.100.0.9"
PORT = 5556
context = zmq.Context()
subscriber = context.socket(zmq.SUB)

# Subscribe to all messages
subscriber.setsockopt_string(zmq.SUBSCRIBE, "")
# Keep only the latest verdict. The ones published while a handover is running
# would otherwise queue up and be replayed afterwards, already stale, firing a
# second handover straight away. Must be set before connect().
subscriber.setsockopt(zmq.CONFLATE, 1)

subscriber.connect(f"tcp://{PUB_IP}:{PORT}")

# Guard time after a handover. The sniffer does not follow the UE: it stays on
# the old band, keeps seeing the jammer and reports jamming again, so without a
# guard the system ping-pongs between bands for as long as the jammer is on.
GUARD_SECONDS = float(os.environ.get("GUARD_SECONDS", "45"))

# Consecutive verdicts asking for a handover before acting. Replaces the old
# `severity > 0.5` test, which could not be satisfied by an intermittent or swept
# jammer: `severity` is the peak FRACTION OF WINDOWS that voted jamming, i.e. a
# duty cycle, not an intensity. Measured 14 sep 2026: a 0.5s/0.5s pulsed jammer
# was detected in 18 of 18 cycles but peaked at 0.44, and a chirp at 0.26, so
# reaction executed 0 handovers out of 29 requests. The detector's own `handover`
# flag was right in all seven waveforms tested; what it needed was confirmation
# over time, not a level.
CONSECUTIVE = int(os.environ.get("CONSECUTIVE", "2"))

last_handover = 0.0
consecutive = 0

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

        if handover is not True:
            consecutive = 0
            continue

        consecutive += 1
        if consecutive < CONSECUTIVE:
            print(
                f"Jamming detected ({consecutive}/{CONSECUTIVE} consecutive "
                f"cycles). Waiting for confirmation."
            )
            continue

        since = time.monotonic() - last_handover
        if since < GUARD_SECONDS:
            print(
                f"Jamming detected, but still within the guard time "
                f"({since:.0f}/{GUARD_SECONDS} s). Ignored."
            )
            continue

        print(
            f"Jamming detected in {consecutive} consecutive cycles "
            f"(severity={jamming_percent:.2f}, informational). "
            f"Executing handover..."
        )

        try:
            result = subprocess.run(
                ["/gnb/do_handover.sh"],
                check=True,
                text=True,
                capture_output=True
            )

            print("Handover completed")
            print(result.stdout)

        except subprocess.CalledProcessError as e:
            print(f"Handover failed: {e}")
            print(e.stderr)

        finally:
            # Starts when the band has actually changed, not when the verdict
            # arrived: the handover itself takes 3-4 s.
            last_handover = time.monotonic()
            consecutive = 0

    except json.JSONDecodeError:
        print(f"Invalid JSON received: {message}")

    except KeyboardInterrupt:
        print("Stopping subscriber...")
        break

    except Exception as e:
        print(f"Error: {e}")