# Deployment of DetAction network

## Network deployment

1. **Core deployment and gNB container**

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

2. **UE deployment**

    Configure Quectel (Terminal 1):
    ```shell
    sudo chmod 777 /dev/ttyUSB3
    cd UE/quectel-CM/python_at
    poetry run python at_testbed_77.py
    ```

    Connect the Quectel (Terminal 2):
    ```shell
    cd UE/quectel-CM/
    sudo ./quectel-CM -s internet
    ```

    See metric report in real time (Terminal 1):
    ```shell
    poetry run python periodic_signal_quality5g.py <file_name>
    ```