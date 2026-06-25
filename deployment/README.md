# Deployment of DetAction network

## Network deployment (ALEX)

Start containers (Terminal 1):
```shell
docker compose up -d
```

SIM registration and AMF logs (Terminal 1):
```shell
cd core5g/
./register_subscribers.sh
docker logs -f amf
```

gNB deployment (Terminal 2):
```shell
docker exec -it gnb /bin/bash
./build/apps/gnb/gnb -c gnb_config.yaml
```

To stop and remove the network (Terminal 1):
```
docker compose down -v
```

## UE and Sniffer deployment (KRATOS)

Start containers (Terminal 1):
```shell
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
poetry run python at_testbed_78.py
```

Connect the Quectel (Terminal 2):
```shell
docker exec -it quectel_modem bash
cd quectel-CM/
sudo ./quectel-CM -s internet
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

