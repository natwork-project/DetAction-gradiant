# Deployment of DetAction network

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

## Handover (ALEX)
To force the intra-band handover between 3.9GHz and 4.2GHz (once the network is up):
```shell
cd gnb/
./do_handover.sh
```

