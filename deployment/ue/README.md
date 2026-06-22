# Quectel Utils

This repository contains useful tools and scripts to work with Quectel modules.

NOTE: The repository is in an early stage, it will be more complete and documented as soon as possible.

## Description

Currently, this repository contains two directories:

- _**python_at**_: Useful Python scripts for sending AT commands to the Quectel module. It also contains several configuration scripts.
- _**quectel-CM**_: Quectel's Connection Manager tool.


Tested modules:

- RM500Q-GL (with its evaluation board).
- RM510Q-GL (with its evaluation board).

## Usage

### Python scripts for sending AT commands (_/python_at_)

TODO: documentation and organization of scripts.

This directory contains the code for Quectel's Connection Manager tool.


### Quectel-CM

This directory contains the code for Quectel's Connection Manager tool.

#### Compilation

```bash
# Install dependencies
sudo apt install make
sudo apt install gcc
sudo apt install net-tools
sudo apt install udhcpc

# Compile and setup quectel-CM
cd quectel-CM
make
sudo mkdir /usr/share/udhcpc/
sudo cp default.script /usr/share/udhcpc/
```

#### Usage

Connect evaluation board with the module to your PC using a USB cable.

Then power on the module. According to the following image, first power on the A switch and then the B switch.

![](quectel-rm500q-evaluation-board.png "Quectel RM500Q evaluation board switches")

Then, give permissions to the USB port and execute the Quectel CM with the following commands:

```bash
sudo chmod 777 /dev/ttyUSB3 # the module normally uses ttyUSB3
sudo ./quectel-CM -s <apn> # typically, for our own deployments: <apn>=internet
```
### Possible issues
#### SIM detection
The following comand gives you the modem ID in order to check its general information.
```bash
sudo mmcli -L
```
Now, all the modem information can be consulted with the following command:
```bash
sudo mmcli -m <ID>
```
If the SIM inserted is not detected, you will have to activate the slot with this command:
```bash
sudo mmcli -m 0 --set-primary-sim-slot=1
```

#### Change the frequency band
For instance, if the modem is working with the band 78, it is possible to switch to band 77 by running this command:
```bash
LAB5G-PR-13530-quectel-utils/python_at$ poetry run python at_testbed_77.py
```

#### Change mode by default (manually)
For instance, to change the default mode to 5G SA:
```bash
sudo minicom -D /dev/ttyUSB2
AT+QNWPREFCFG="mode_pref",NR5G
```
Check the changues (minicom):
```bash
AT+QNWPREFCFG="mode_pref"
```
And configure the specific band:
```bash
AT+QNWPREFCFG="nr5g_band",77
```
* Exit minicom with Ctrl+A + X

#### Browse through internet
Once the Quectel has been connected to the network (even if you succesfully do ping 8.8.8.8), in order to browse through internet, you need to modify the file */etc/resolv.conf* and add the following line:
```bash
nameserver 8.8.8.8
```
