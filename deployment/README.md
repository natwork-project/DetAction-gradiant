# Deployment of DetAction network

Bring the pieces up in this order — each one depends on the previous:

1. `rf-matrix/` — attenuations
2. `network/` — 5G core and gNB (ALEX)
3. `ue/` — UE and sniffer (KRATOS). Creates the `ue_default` network
4. Quectel — attach the modem, generate traffic
5. `xapps/detection/` — joins `ue_default`, so `ue/` must already be up
6. `Jammer_Config/` — the stimulus, whenever you want to jam

## RF Matrix configuration
Configure attenuations:
```shell
cd rf-matrix/
./config_rf_matrix.sh
```

## Network deployment (ALEX)

Start containers (Terminal 1):
```shell
cd network/
docker compose up -d
```

SIM registration and AMF logs (Terminal 1):
```shell
cd core5g/
./register_subscribers.sh
docker logs -f amf
```

To stop and remove the network (Terminal 1):
```
docker compose down -v
```

## UE and Sniffer deployment (KRATOS)

Start containers (Terminal 1):
```shell
cd ue/
docker compose up -d
```

To stop and remove the containers (Terminal 1):
```
docker compose down -v
```

## Quectel

Configure Quectel (Terminal 1):
```shell
docker exec -it quectel_modem bash
cd python_at/
poetry run python at_testbed_77.py
```

Connect the Quectel (Terminal 2):
```shell
docker exec -it quectel_modem bash
./start_quectel.sh
```

To generate UL traffic (Terminal 1)
```shell
iperf3 -c 10.45.0.1 -u -b 20M -t 60
```

See metric report in real time (Terminal 1):
```shell
poetry run python periodic_signal_quality5g.py
```

## Sniffer

Web Server (GNU Radio GUI):
- Go to http://10.100.0.9:6080/vnc.html with password "detaction"
- You can open GNUradio and manage the USRP with the terminal as well
- GNUradio flowgraphs must be saved at app/gnuradio_files

To feed the detection xApp, `capt_UL.grc` needs a **ZMQ PUB Sink** as one more
output of the selector it already has, listening on `tcp://0.0.0.0:5555`. It must
be `0.0.0.0` and not `127.0.0.1`, or the xApp container cannot reach it.

## Jamming (B210)

Build the image once (Terminal 1):
```shell
cd Jammer_Config/
./build.sh
```

Edit `config.env` (waveform, `FREQ`, `SAMP_RATE`, `GAIN`, duty cycle), then transmit:
```shell
./run.sh
```

Stop with `Ctrl-C`. See `Jammer_Config/README.md` for the parameters.

## Detection xApp

Requires the `ue/` compose to be up: the xApp joins its network to reach the
sniffer by container name, and the flowgraph must already have the ZMQ PUB Sink.

Start the xApp (Terminal 1):
```shell
cd xapps/detection/
docker compose up -d --build
```

It publishes one JSON verdict per decision cycle on port **5556**, which is the
interface for the handover xApp. Follow the verdicts in real time:
```shell
docker logs -f detaction_xapp
```

To stop and remove the xApp (Terminal 1):
```
docker compose down
```

See `xapps/detection/README.md` for more details.

## Handover (ALEX)
To force the intra-band handover between 3.9GHz and 4GHz (once the network is up):
```shell
cd gnb/
./do_handover.sh
```

